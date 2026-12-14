"""Tests of DeltaStore's own behaviour: see test_stores for those of every store"""

import datetime as dt
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from deltalake import DeltaTable
from deltalake.exceptions import CommitFailedError, DeltaError
from deltalake.transaction import AddAction
from models import Evolving, EvolvingBefore, Node, registry

from pyrsistable import (
    Identifiable,
    IdField,
    IncompatibleSchemaError,
    UnknownObjectError,
    UnsupportedTypeError,
    WriteConflictError,
)
from pyrsistable import delta_store as module
from pyrsistable.delta_store import DeltaStore
from pyrsistable.events import Timelined
from pyrsistable.query import select


@pytest.fixture
def store_kind() -> str:
    return "Delta"


@dataclass(kw_only=True)
class Timed(Identifiable):
    name: IdField[str]
    wait: dt.timedelta
    at: dt.time
    key: UUID
    waits: list[dt.timedelta] = field(default_factory=list)
    by_key: dict[UUID, dt.time] = field(default_factory=dict)


@dataclass(kw_only=True)
class TimedBefore(Identifiable):
    name: IdField[str]
    wait: int
    at: dt.time
    key: UUID


registry.register("Timed", Timed)
registry.register("TimedBefore", TimedBefore)

KEY = UUID(int=7)


def tables(tmp_path, name: str) -> list[DeltaTable]:
    """The tables of the type registered as name"""
    schemas = sorted((tmp_path / name).glob("*.arrowschema"))
    return [DeltaTable(str(s.with_suffix(""))) for s in schemas]


def test_repr(store, tmp_path):
    assert repr(store) == f"DeltaStore('file://{tmp_path.as_posix()}')"


def test_a_table_per_schema(store, make_store, tmp_path, redefine):
    EvolvingBefore(name="old").write(store)
    redefine(EvolvingBefore, Evolving)
    Evolving(name="new", added=1).write(store)

    # Each named by a hash of its schema, which is recorded beside it
    old, new = sorted(tables(tmp_path, "EvolvingBefore"), key=lambda t: t.version())
    assert [f.name for f in old.schema().fields][-1] == "_data"
    assert {
        len(p.stem) for p in (tmp_path / "EvolvingBefore").glob("*.arrowschema")
    } == {16}
    assert len(old.file_uris()) == len(new.file_uris()) == 1

    # Written again with the schema as it was: to its own table
    Evolving(name="newer", added=2).write(store)
    assert len(tables(tmp_path, "EvolvingBefore")) == 2

    # A field added since reads as its default, also once its table's files are merged
    for fresh in (make_store(), make_store()):
        assert Evolving.read(fresh, name="old") == Evolving(name="old", added=7)
        assert Evolving.read(fresh, name="new") == Evolving(name="new", added=1)
        fresh.compact()


def test_compact_merges_files_and_vacuum_deletes_them(store, make_store, tmp_path):
    node = Node(name="a")
    node.write(store)
    first = dt.datetime.now(dt.UTC)
    node.next = Node(name="b")
    node.write(store)
    Node(name="c").write(store)

    (table,) = tables(tmp_path, "Node")
    files = len(table.file_uris())
    assert files > 1 and len(list((tmp_path / "Node").rglob("*.parquet"))) == files

    store.compact()
    table.update_incremental()
    assert len(table.file_uris()) == 1
    # Those merged are kept, e.g. for whoever is reading them, until deleted
    assert len(list((tmp_path / "Node").rglob("part-*.parquet"))) == files + 1
    store.vacuum(retention_hours=0)
    assert len(list((tmp_path / "Node").rglob("part-*.parquet"))) == 1

    # Every version is kept
    for reader in (store, make_store()):
        assert Node.read(reader, name="a") == node
        assert Node.read(reader, name="a", entry_time=first) == Node(name="a")
        assert Node.read(reader, name="c") == Node(name="c")

    # And written to as before
    Node(name="d").write(store)
    assert Node.read(make_store(), name="d") == Node(name="d")


def test_times_are_held_as_delta_can(store, tmp_path):
    timed = Timed(
        name="t",
        wait=dt.timedelta(hours=1, microseconds=5),
        at=dt.time(3, 4, 5),
        key=KEY,
        waits=[dt.timedelta(days=2)],
        by_key={KEY: dt.time(6)},
    )
    timed.write(store)
    assert Timed.read(store, name="t") == timed

    (table,) = tables(tmp_path, "Timed")
    (row,) = pq.read_table(table.file_uris()[0]).to_pylist()
    assert row["_data"] == {
        "name": "t",
        "wait": 3_600_000_005,
        "at": 11_045_000_000,
        "key": str(KEY),
        "waits": [172_800_000_000],
        "by_key": [(str(KEY), 21_600_000_000)],
    }


def test_type_changed_to_one_held_alike_raises(store, redefine):
    TimedBefore(name="t", wait=5, at=dt.time(1), key=KEY).write(store)
    redefine(TimedBefore, Timed)
    # Both held as integers by Delta: told apart by the schema recorded beside the table
    with pytest.raises(IncompatibleSchemaError, match="_data.wait is duration"):
        Timed(name="u", wait=dt.timedelta(1), at=dt.time(1), key=KEY).write(store)


def test_time_is_not_queried(store):
    timed = Timed(name="t", wait=dt.timedelta(1), at=dt.time(1), key=KEY)
    timed.write(store)
    for column, value in ((Timed.c.wait, dt.timedelta(1)), (Timed.c.at, dt.time(1))):
        with pytest.raises(UnsupportedTypeError, match="cannot query (wait|at)"):
            store.exec(select(Timed).where(column == value))
    assert store.exec(select(Timed).where(Timed.c.key == KEY)) == [timed]


def test_times_without_a_zone_are_of_utc(make_store, tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("No way to set the time zone")
    first = dt.datetime.now(dt.UTC)
    node = Node(name="a")
    node.write(make_store())

    # As Spark rewrites a table's files, e.g. to merge them: its times as INT96, which has no zone
    (table,) = tables(tmp_path, "Node")
    (uri,) = table.file_uris()
    file = Path(uri.removeprefix("file://")).with_name("spark.parquet")
    pq.write_table(pq.read_table(uri), file, use_deprecated_int96_timestamps=True)
    stat = file.stat()
    added = AddAction(
        file.name, stat.st_size, {}, int(stat.st_mtime * 1000), False, "{}"
    )
    table.create_write_transaction([added], "overwrite", table.schema())
    assert pq.read_schema(file).field("_entry_time").type.tz is None

    # Wherever this is: they are not read as of its zone
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    try:
        store = make_store()
        read = Node.read(store, name="a")
        entered = read.object_entry_time
        assert read == node and entered and first < entered < dt.datetime.now(dt.UTC)
        with pytest.raises(UnknownObjectError):
            Node.read(store, name="a", entry_time=first)
        # Nor compared as if they were, when it is written again
        read.next = Node(name="b")
        read.write(store)
        assert Node.read(make_store(), name="a") == read
    finally:
        monkeypatch.undo()
        time.tzset()


class ZonedState(TypedDict, total=False):
    name: str


class Zoned(Timelined[ZonedState]): ...


registry.register("Zoned", Zoned)


def test_event_times_without_a_zone_are_of_utc(make_store, tmp_path, monkeypatch):
    """As Databricks writes the events it adds to the table"""
    if sys.platform == "win32":
        pytest.skip("No way to set the time zone")
    first = dt.datetime.now(dt.UTC)
    timeline = Zoned("a").timeline(make_store())
    timeline.create({"name": "a"})
    timeline.amend({"name": "b"})

    # Its files merged as Spark merges them: its times as INT96, which has no zone
    table = DeltaTable(str(tmp_path / "_events"))
    rows = pa.concat_tables(
        pq.read_table(uri.removeprefix("file://")) for uri in table.file_uris()
    )
    file = tmp_path / "_events" / "timeline_type=Zoned" / "spark.parquet"
    pq.write_table(rows, file, use_deprecated_int96_timestamps=True)
    stat = file.stat()
    added = AddAction(
        "timeline_type=Zoned/spark.parquet",
        stat.st_size,
        {"timeline_type": "Zoned"},
        int(stat.st_mtime * 1000),
        False,
        "{}",
    )
    table.create_write_transaction(
        [added], "overwrite", table.schema(), partition_by=["timeline_type"]
    )
    assert pq.read_schema(file).field("_entry_time").type.tz is None

    # Wherever this is: they are not read as of its zone
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    try:
        timeline = Zoned("a").timeline(make_store())
        times = [e.object_entry_time for e in timeline.events()]
        assert all(t and first < t < dt.datetime.now(dt.UTC) for t in times)
        assert timeline.state(entry_time=first) == {}
        # Nor compared as if they were, when an event is added
        timeline.amend({"name": "c"})
        assert timeline.state() == {"name": "c"}
    finally:
        monkeypatch.undo()
        time.tzset()


def test_table_yet_to_be_made_is_ignored(store, tmp_path):
    # As left by a write which failed between recording its schema and making its table
    (tmp_path / "Node").mkdir()
    (tmp_path / "Node" / "0123456789abcdef.arrowschema").write_bytes(b"")
    with pytest.raises(UnknownObjectError):
        Node.read(store, name="a")
    Node(name="a").write(store)
    assert Node.read(store, name="a") == Node(name="a")


def concurrently(store: DeltaStore, monkeypatch, write):
    """Calls write during store's next write, after it has checked for conflicts, before it writes"""
    _write = store._write

    def interleaved(*args):
        write()
        _write(*args)

    monkeypatch.setattr(store, "_write", interleaved)


def committing(monkeypatch, before):
    """Calls before with the number of commits attempted, before each: returns those attempted, by their mode"""
    write_deltalake, modes = module.write_deltalake, []

    def write(*args, mode, **kwargs):
        modes.append(mode)
        before(len(modes))
        return write_deltalake(*args, mode=mode, **kwargs)

    monkeypatch.setattr(module, "write_deltalake", write)
    return modes


def test_concurrent_write_conflicts(make_store, monkeypatch):
    store, other = make_store(), make_store()
    Node(name="a").write(store)
    mine, theirs = Node.read(store, name="a"), Node.read(other, name="a")

    theirs.next = Node(name="b")
    concurrently(store, monkeypatch, lambda: theirs.write(other))
    mine.next = Node(name="c")
    with pytest.raises(WriteConflictError, match="Node/.* was written at .* during"):
        mine.write(store)

    # Nothing written, as both were of one batch
    assert Node.read(store, name="a") == theirs
    with pytest.raises(UnknownObjectError):
        Node.read(store, name="c")


def test_concurrent_first_write_conflicts(make_store, monkeypatch):
    store, other = make_store(), make_store()
    concurrently(store, monkeypatch, lambda: Node(name="a").write(other))
    with pytest.raises(WriteConflictError, match="Node/.* was written at .* during"):
        Node(name="a", next=Node(name="b")).write(store)


def test_concurrent_write_force_overwrite(make_store, monkeypatch):
    store, other = make_store(), make_store()
    Node(name="a").write(store)
    mine = Node.read(store, name="a")

    concurrently(
        store, monkeypatch, lambda: Node(name="a", next=Node(name="b")).write(other)
    )
    mine.next = Node(name="c")
    # Begun before the concurrent write, so of an earlier entry time: it cannot overwrite it
    with pytest.raises(WriteConflictError, match="Node/.* was written at .* during"):
        mine.write(store, force_overwrite=True)
    assert Node.read(store, name="a") != mine

    # Again: now found by its check
    with pytest.warns(UserWarning, match="Overwriting"):
        mine.write(store, force_overwrite=True)
    assert Node.read(store, name="a") == mine


def test_write_is_checked_again_if_its_table_changes(make_store, monkeypatch):
    store, other = make_store(), make_store()
    Node(name="a").write(store)

    # Between the check and the commit: of another object, so no conflict
    modes = committing(
        monkeypatch, lambda n: n == 1 and Node(name="other").write(other)
    )
    Node(name="b").write(store)
    # Refused, then committed
    assert modes == ["append", "append", "append"]
    assert Node.read(other, name="b") == Node(name="b")
    assert Node.read(store, name="other") == Node(name="other")


def test_write_conflicts_if_its_object_changes_since_checked(make_store, monkeypatch):
    store, other = make_store(), make_store()
    Node(name="a").write(store)
    mine = Node.read(store, name="a")
    theirs = Node(name="a", next=Node(name="b"))

    committing(monkeypatch, lambda n: n == 1 and theirs.write(other))
    mine.next = Node(name="c")
    with pytest.raises(WriteConflictError, match="Node/.* was written at .* during"):
        mine.write(store)
    assert Node.read(store, name="a") == theirs


def test_table_always_changing_conflicts(store, monkeypatch):
    Node(name="a").write(store)

    def refused(*args, **kwargs):
        raise CommitFailedError("Changed")

    monkeypatch.setattr(module, "write_deltalake", refused)
    with pytest.raises(WriteConflictError, match="Node was written concurrently"):
        Node(name="b").write(store)


def test_table_made_concurrently_is_written_to(make_store, monkeypatch):
    store, other = make_store(), make_store()
    modes = committing(
        monkeypatch, lambda n: n == 1 and Node(name="other").write(other)
    )
    Node(name="a").write(store)
    # Mine, which found it made; theirs; mine again
    assert modes == ["error", "error", "append"]
    assert Node.read(other, name="a") == Node(name="a")
    assert Node.read(store, name="other") == Node(name="other")


@pytest.mark.parametrize("made", [False, True])
def test_other_failures_are_raised(store, monkeypatch, made):
    if made:
        Node(name="a").write(store)

    def failing(*args, **kwargs):
        raise DeltaError("Disk full")

    monkeypatch.setattr(module, "write_deltalake", failing)
    with pytest.raises(DeltaError, match="Disk full"):
        Node(name="b").write(store)
