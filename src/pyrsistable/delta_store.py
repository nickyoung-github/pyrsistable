import datetime as dt
from collections.abc import Iterator, Mapping, Sequence
from hashlib import sha256
from threading import RLock
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from deltalake import CommitProperties, DeltaTable, write_deltalake
from deltalake.exceptions import CommitFailedError, DeltaError, TableNotFoundError

from .arrow import ArrowConverter, UnsupportedTypeError
from .fs_store import _EVENT_SCHEMA, _EVENTS, FSStore, RecordFormat
from .persistable import Persistable
from .persistable_id import PersistableId
from .persistable_store import WriteConflictError

if TYPE_CHECKING:
    import sqlalchemy as sa

_SCHEMA_SUFFIX = ".arrowschema"
_NO_RETRIES = CommitProperties(max_commit_retries=0)
# Of a write whose table changes as it is checked, before it is a conflict
_ATTEMPTS = 5


def _folder(file: str) -> str:
    # Of a file as duckdb names it, whose separators are the file system's
    return file.replace("\\", "/").rpartition("/")[0]


def _stored(arrow_type: pa.DataType) -> pa.DataType:
    # As Delta holds it: which has no type for a duration or a time of day, held as their microseconds
    if pa.types.is_duration(arrow_type) or pa.types.is_time(arrow_type):
        return pa.int64()
    if pa.types.is_struct(arrow_type):
        return pa.struct([f.with_type(_stored(f.type)) for f in arrow_type])
    if pa.types.is_map(arrow_type):
        return pa.map_(
            arrow_type.key_field.with_type(_stored(arrow_type.key_type)),
            arrow_type.item_field.with_type(_stored(arrow_type.item_type)),
            keys_sorted=arrow_type.keys_sorted,
        )
    if pa.types.is_list(arrow_type):
        return pa.list_(
            arrow_type.value_field.with_type(_stored(arrow_type.value_type))
        )
    return arrow_type


class DeltaStore(FSStore):
    """An FSStore whose files are those of Delta tables: one for each schema a type has been written with, named by
    a hash of it, so that the files of a table may be merged (see compact) and a field added since still reads as its
    default. A write is a commit to the table of each type written"""

    def __init__(
        self,
        url: str,
        arrow_converter: ArrowConverter | None = None,
        require_load_of_existing: bool = False,
        storage_options: dict[str, str] | None = None,
    ):
        """storage_options: as deltalake takes them, e.g. the credentials of an object store"""
        super().__init__(
            url, RecordFormat.Parquet, arrow_converter, require_load_of_existing
        )
        self.__storage_options = storage_options
        # By path. A table's schema, as the type was written, is recorded beside it, as Delta holds only that stored
        self.__tables: dict[str, tuple[DeltaTable, pa.StructType]] = {}
        # The schemas of the tables, by the directory of their files as duckdb names it
        self.__file_types: dict[str, pa.StructType] = {}
        # Tables are refreshed, and written as they were when checked, by one thread at a time
        self.__lock = RLock()

    def __repr__(self) -> str:
        return f"DeltaStore({self._fs.unstrip_protocol(str(self._root))!r})"

    def __table(self, path: str) -> tuple[DeltaTable, pa.StructType] | None:
        """The table at path, as it now is, and its schema: None if it is yet to be made"""
        try:
            if (known := self.__tables.get(path)) is not None:
                known[0].update_incremental()
                return known
            table = DeltaTable(
                self._fs.unstrip_protocol(path), storage_options=self.__storage_options
            )
        except TableNotFoundError:
            return None
        schema = pa.ipc.read_schema(
            pa.BufferReader(self._fs.cat_file(f"{path}{_SCHEMA_SUFFIX}"))
        )
        known = self.__tables[path] = table, pa.struct(schema)
        return known

    def __all(self, directory: Any) -> Iterator[tuple[DeltaTable, pa.StructType]]:
        """The tables in directory, as they now are, and their schemas"""
        for schema in self._fs.glob(f"{directory}/*{_SCHEMA_SUFFIX}"):
            if (known := self.__table(schema.removesuffix(_SCHEMA_SUFFIX))) is not None:
                yield known

    def _files(self, typ: type[Persistable]) -> list[str]:
        with self.__lock:
            files = []
            for table, schema in self.__all(self._directory(typ)):
                uris = table.file_uris()
                self.__file_types |= {_folder(uri): schema for uri in uris[:1]}
                files += uris
            return files

    _source = _files

    def _file_type(self, path: str) -> pa.StructType:
        return self.__file_types[_folder(path)]

    def __events(self) -> DeltaTable | None:
        """The table of events, as it now is: None if it is yet to be made"""
        try:
            return DeltaTable(
                self._fs.unstrip_protocol(f"{self._root}/{_EVENTS}"),
                storage_options=self.__storage_options,
            )
        except TableNotFoundError:
            return None

    def _event_source(self, timeline_type: str) -> list[str]:
        if not (table := self.__events()):
            return []
        return table.file_uris(
            file_pruning_predicate=[("timeline_type", "=", timeline_type)]
        )

    def _put_events(self, events: Sequence[dict[str, Any]], entry_time: dt.datetime):
        """A commit to the one table of events, which is partitioned by the class of object. It is refused if a
        timeline already has an event of the number of one of these"""
        uri = self._fs.unstrip_protocol(f"{self._root}/{_EVENTS}")
        rows = pa.Table.from_pylist(list(events), _EVENT_SCHEMA)
        for _ in range(_ATTEMPTS):
            # Checked against the table as it is now or later, then added to it only if it is still as it is now:
            # so nothing can have been written between the two
            table = self.__events()
            self._check_events(events)
            try:
                if table is None:
                    write_deltalake(
                        uri,
                        rows,
                        mode="error",
                        partition_by=["timeline_type"],
                        storage_options=self.__storage_options,
                    )
                else:
                    write_deltalake(
                        table, rows, mode="append", commit_properties=_NO_RETRIES
                    )
                return
            except CommitFailedError:
                pass
            except DeltaError:
                # Made since by another writer, if it now exists
                if table is not None or not self.__events():
                    raise
        raise WriteConflictError(f"Events were written concurrently, {_ATTEMPTS} times")

    def _queried(
        self, column: "sa.ColumnElement", path: tuple[str, ...], hint: Any
    ) -> "sa.ColumnElement":
        arrow_type = self._arrow.arrow_type(hint)
        if _stored(arrow_type) != arrow_type:
            raise UnsupportedTypeError(
                f"{self!r} cannot query {'.'.join(path)}: it is of type {arrow_type}, which Delta has not"
            )
        return column

    def _write(
        self,
        batches: Sequence[tuple[type[Persistable], list[dict[str, Any]]]],
        entry_time: dt.datetime,
        expected: Mapping[PersistableId, dt.datetime | None],
        events: Sequence[dict[str, Any]] = (),
    ):
        # A commit per batch, in order, as FSStore writes a file per batch: so not atomic of several types
        versions = {str(i): v for i, v in expected.items()}
        for typ, records in batches:
            table = self._table(typ, records)
            ids = [r["_object_id"] for r in records]
            with self.__lock:
                for _ in range(_ATTEMPTS):
                    if self.__append(typ, table, ids, entry_time, versions):
                        break
                else:
                    raise WriteConflictError(
                        f"{typ.__qualname__} was written concurrently, {_ATTEMPTS} times"
                    )
        if events:
            with self.__lock:
                self._put_events(events, entry_time)

    def __append(
        self,
        typ: type[Persistable],
        table: pa.Table,
        ids: list[str],
        entry_time: dt.datetime,
        expected: Mapping[str, dt.datetime | None],
    ) -> bool:
        """Appends the records of typ, of the objects of ids, to the table of their schema, if those objects are of the
        versions expected: or, if not expected (i.e. forcing an overwrite), of versions earlier than entry_time, as one
        written since this write began would otherwise remain the latest. False if the table has changed since they
        were checked, by which they may have: to be checked again"""
        # Across the type's tables, as they now are: those of other schemas are of its earlier versions. A write to
        # another of them since, i.e. by a writer with another version of the type, is not seen
        latest = {}
        if files := self._files(typ):
            with self._cursor() as conn:
                versions = conn.sql(
                    "SELECT _object_id, max(_entry_time)::TIMESTAMPTZ FROM read_parquet(?, union_by_name = true) "
                    "WHERE _object_id IN (SELECT unnest(?)) GROUP BY _object_id",
                    params=[files, ids],
                ).to_arrow_table()
            latest = dict(zip(*(c.to_pylist() for c in versions.columns), strict=True))
        if conflicts := [
            f"{i} was written at {t}, during this write"
            for i, t in ((i, latest.get(i)) for i in ids)
            if (
                t != expected[i] if i in expected else t is not None and t >= entry_time
            )
        ]:
            raise WriteConflictError("; ".join(conflicts))

        name = sha256(str(pa.struct(table.schema)).encode()).hexdigest()[:16]
        path = f"{self._directory(typ)}/{name}"
        stored = table.cast(
            pa.schema([f.with_type(_stored(f.type)) for f in table.schema])
        )
        uri = self._fs.unstrip_protocol(path)
        known = self.__tables.get(path)
        try:
            if known is None:
                self._fs.write_bytes(
                    f"{path}{_SCHEMA_SUFFIX}", table.schema.serialize().to_pybytes()
                )
                write_deltalake(
                    uri, stored, mode="error", storage_options=self.__storage_options
                )
            else:
                # Refused if the table is not as when checked
                write_deltalake(
                    known[0], stored, mode="append", commit_properties=_NO_RETRIES
                )
        except CommitFailedError:
            return False
        except DeltaError:
            # Made since by another writer, if it now exists
            if known is not None or not DeltaTable.is_deltatable(
                uri, storage_options=self.__storage_options
            ):
                raise
            return False
        return True

    def compact(self):
        """Merges the files of each table into one, which is faster to read. Those merged are left for vacuum to delete,
        as they may still be being read. The events are put in order of their timelines, so that reading one timeline
        skips the rest of the file"""
        with self.__lock:
            for table, _ in self.__all(f"{self._root}/**"):
                table.optimize.compact()
                table.create_checkpoint()
            if events := self.__events():
                events.optimize.z_order(["timeline_name", "number"])
                events.create_checkpoint()

    def vacuum(self, retention_hours: int | None = None):
        """Deletes the files which are no longer of their tables, e.g. since compact merged them, and are older than
        retention_hours: by default Delta's, a week"""
        with self.__lock:
            tables = [table for table, _ in self.__all(f"{self._root}/**")]
            for table in (*tables, *filter(None, [self.__events()])):
                table.vacuum(
                    retention_hours, dry_run=False, enforce_retention_duration=False
                )
