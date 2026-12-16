"""Tests of FSStore's own behaviour: see test_stores for those of every store"""

import datetime as dt
import sys
from dataclasses import dataclass
from ipaddress import IPv4Address
from pathlib import Path
from uuid import uuid4

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from models import (
    Counterparty,
    Deal,
    Evolving,
    EvolvingBefore,
    EvolvingRetyped,
    Node,
    TradingBook,
    registry,
)
from pydantic_core import core_schema

from pyrsistable import (
    FSStore,
    Identifiable,
    IdField,
    IncompatibleSchemaError,
    ObjectRecord,
    RecordFormat,
    UnknownObjectError,
    UnsupportedTypeError,
    persistable_arrow_converter,
)
from pyrsistable import fs_store as module
from pyrsistable.arrow import dataclass_fields
from pyrsistable.query import select


@pytest.fixture(params=list(RecordFormat), ids=lambda f: f.name)
def store(request, tmp_path) -> FSStore:
    return FSStore(f"file://{tmp_path}", record_format=request.param)


@pytest.fixture
def json_store(tmp_path) -> FSStore:
    return FSStore(f"file://{tmp_path}", record_format=RecordFormat.Json)


def test_repr(json_store, tmp_path):
    # Of its root as a URL: so with / on Windows too
    root = tmp_path.as_posix()
    assert repr(json_store) == f"FSStore('file://{root}', RecordFormat.Json)"


def test_failed_write_leaves_no_dangling_reference(json_store, monkeypatch):
    put = FSStore._put

    def failing(self, path, data):
        if "Counterparty" in str(path) and str(path).endswith(".json"):
            raise OSError("Disk full")
        return put(self, path, data)

    monkeypatch.setattr(FSStore, "_put", failing)
    deal = Deal(
        deal_id="D", counterparty=Counterparty(name="Acme"), book=TradingBook(name="B")
    )
    with pytest.raises(OSError, match="Disk full"):
        deal.write(json_store)
    # Not written, as written after the counterparty it references
    with pytest.raises(UnknownObjectError):
        Deal.read(json_store, deal_id="D")


def test_parquet_records_written_before_active(tmp_path):
    # As written before ObjectRecord._active was added: in no file, so read as its default
    before = persistable_arrow_converter()
    before.add_struct(
        lambda t: (
            {k: v for k, v in (dataclass_fields(t) or {}).items() if k != "_active"}
            if issubclass(t, ObjectRecord)
            else None
        )
    )
    node = Node(name="a")
    node.write(FSStore(f"file://{tmp_path}", arrow_converter=before))
    store = FSStore(f"file://{tmp_path}")
    assert Node.read(store, name="a") == node
    # And found by a query, which leaves out what is deleted
    assert store.exec(select(Node).limit(1)) == [node]
    Node(name="b").write(store)
    node.del_(store)
    assert store.exec(select(Node).order_by(Node.c.name)) == [Node(name="b")]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows doesn't support chmod")
def test_unreadable_file_raises(store, tmp_path):
    Counterparty(name="Acme").write(store)
    for path in (tmp_path / "Counterparty").iterdir():
        path.chmod(0)

    try:
        with pytest.raises(duckdb.IOException):
            Counterparty.read(store, name="Acme")
    finally:
        for path in (tmp_path / "Counterparty").iterdir():
            path.chmod(0o644)


def test_dangling_reference_raises(tmp_path):
    store = FSStore(f"file://{tmp_path}", record_format=RecordFormat.Json)
    deal = Deal(
        deal_id="D0", counterparty=Counterparty(name="Acme"), book=TradingBook(name="B")
    )
    store.write([deal])
    for path in (tmp_path / "Counterparty").iterdir():
        path.unlink()

    with pytest.raises(RuntimeError, match="Failed to load references"):
        Deal.read(store, deal_id="D0")


@pytest.mark.parametrize("record_format", list(RecordFormat), ids=lambda f: f.name)
def test_non_local_filesystem(record_format):
    store = FSStore(f"memory://{uuid4().hex}", record_format=record_format)
    deals = [
        Deal(
            deal_id=f"D{i}",
            counterparty=Counterparty(name="Acme"),
            book=TradingBook(name="B"),
        )
        for i in range(2)
    ]
    store.write(deals)
    assert store.read([d.object_id for d in deals]) == {d.object_id: d for d in deals}


def test_unusual_paths(tmp_path):
    store = FSStore(f"file://{tmp_path}/it's here")
    Node(name="a").write(store)
    assert Node.read(store, name="a") == Node(name="a")


@pytest.mark.parametrize(
    ("hint", "suggestion"),
    [
        (int | str, r"\. Use DiscriminatedUnion"),
        (Counterparty | TradingBook | None, "Use Reference.*or DiscriminatedUnion"),
        (Counterparty | int, r"\. Use DiscriminatedUnion"),
    ],
    ids=str,
)
def test_union_suggestion(hint, suggestion):
    with pytest.raises(UnsupportedTypeError, match=suggestion):
        persistable_arrow_converter().arrow_type(hint)


@dataclass
class Host(Identifiable):
    name: IdField[str]
    address: IPv4Address


registry.register(Host.__name__, Host)


def schema_files(tmp_path) -> list:
    """The files which record the versions of types' schemas, of either format"""
    return sorted(
        p for p in tmp_path.rglob("*") if p.suffix in (".jsonschema", ".parquetschema")
    )


def test_unrecorded_schema_is_checked(store, redefine, tmp_path):
    # E.g. objects written before schemas were recorded
    Evolving(name="old", added=1).write(store)
    schema_files(tmp_path)[0].unlink()

    redefine(Evolving, EvolvingRetyped)
    with pytest.raises(IncompatibleSchemaError):
        EvolvingRetyped(name="new").write(store)


class Opaque:
    """Validated by a plain function: it has no JSON schema"""

    def __init__(self, value: str):
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Opaque) and other.value == self.value

    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler) -> core_schema.CoreSchema:
        return core_schema.no_info_plain_validator_function(
            lambda v: v if isinstance(v, Opaque) else Opaque(v),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda v: v.value
            ),
        )


@dataclass
class HoldsOpaque(Identifiable):
    name: IdField[str]
    opaque: Opaque


registry.register("HoldsOpaque", HoldsOpaque)


def test_type_without_json_schema(json_store):
    holder = HoldsOpaque(name="h", opaque=Opaque("a"))
    holder.write(json_store)
    assert HoldsOpaque.read(json_store, name="h") == holder


def test_schema_recorded_on_change(store, redefine, tmp_path):
    EvolvingBefore(name="a").write(store)
    EvolvingBefore(name="b").write(store)
    FSStore(f"file://{tmp_path}", record_format=store.record_format).write(
        [EvolvingBefore(name="c")]
    )
    assert len(schema_files(tmp_path)) == 1

    redefine(EvolvingBefore, Evolving)
    Evolving(name="d").write(store)
    assert len(schema_files(tmp_path)) == 2


@dataclass
class Documented(Identifiable):
    """EvolvingBefore with a docstring: its JSON schema differs, its Arrow schema does not"""

    name: IdField[str]


def test_schema_version_of_each_format(store, redefine, tmp_path):
    """Of the Arrow schema in Parquet, and of the JSON schema in JSON"""
    EvolvingBefore(name="a").write(store)
    redefine(EvolvingBefore, Documented)
    Documented(name="b").write(
        FSStore(f"file://{tmp_path}", record_format=store.record_format)
    )
    parquet = store.record_format is RecordFormat.Parquet
    assert len(schema_files(tmp_path)) == (1 if parquet else 2)
    assert {p.suffix for p in schema_files(tmp_path)} == {
        ".parquetschema" if parquet else ".jsonschema"
    }


def test_parquet_custom_type(tmp_path):
    url = f"file://{tmp_path}"
    with pytest.raises(UnsupportedTypeError, match="IPv4Address"):
        Host(name="h", address=IPv4Address("10.0.0.1")).write(FSStore(url))

    converter = persistable_arrow_converter()
    converter.add_type(IPv4Address, pa.string(), str)
    store = FSStore(url, arrow_converter=converter)
    host = Host(name="h", address=IPv4Address("10.0.0.1"))
    host.write(store)
    assert Host.read(store, name="h") == host


def data_files(directory: Path) -> list[Path]:
    """The files of a type's records: not those of its schemas"""
    return sorted(
        p
        for p in directory.iterdir()
        if p.suffix not in (".jsonschema", ".parquetschema")
    )


def test_compact_merges_the_files_of_a_type(store, tmp_path):
    node = Node(name="a")
    node.write(store)
    first = dt.datetime.now(dt.UTC)
    node.next = Node(name="b")
    node.write(store)
    Node(name="c").write(store)
    Counterparty(name="Acme").write(store)
    alone = data_files(tmp_path / "Counterparty")
    assert len(data_files(tmp_path / "Node")) > 2 and len(alone) == 1

    other = FSStore(f"file://{tmp_path}", record_format=store.record_format)
    assert Node.read(other, name="a") == node
    store.compact()
    (merged,) = data_files(tmp_path / "Node")
    # The only file of a type is left as it is
    assert (
        merged.suffix == alone[0].suffix
        and data_files(tmp_path / "Counterparty") == alone
    )

    # Every version is kept: also to a store which had read the files merged
    fresh = FSStore(f"file://{tmp_path}", record_format=store.record_format)
    for reader in (store, other, fresh):
        assert Node.read(reader, name="a") == node
        assert Node.read(reader, name="a", entry_time=first) == Node(name="a")
        assert Node.read(reader, name="c") == Node(name="c")

    # And written to as before, and merged again
    Node(name="d").write(other)
    other.compact()
    assert len(data_files(tmp_path / "Node")) == 1
    assert Node.read(store, name="d") == Node(name="d")
    assert Node.read(store, name="a") == node


@dataclass(frozen=True, kw_only=True)
class Lease(Identifiable):
    """With a field of a type which Parquet has none for: told only by pyarrow's note of the file's schema"""

    name: IdField[str]
    term: dt.timedelta
    signed: dt.datetime


registry.register("Lease", Lease)


def test_compact_keeps_the_types_which_parquet_has_none_for(store, tmp_path):
    signed = dt.datetime(2026, 1, 1, 9, tzinfo=dt.UTC)
    leases = [
        Lease(name=n, term=dt.timedelta(days=d), signed=signed)
        for n, d in (("a", 1), ("b", 365))
    ]
    for lease in leases:
        lease.write(store)

    store.compact()
    (merged,) = data_files(tmp_path / "Lease")
    assert (
        merged.name.count(".") == 2
    )  # Under its own name, not that it was written under until whole
    # A store which has not read it finds it of the type's schema, and so writes to it as before
    fresh = FSStore(f"file://{tmp_path}", record_format=store.record_format)
    assert [Lease.read(fresh, name=lease.name) for lease in leases] == leases
    Lease(name="c", term=dt.timedelta(hours=1), signed=signed).write(fresh)
    assert Lease.read(store, name="c").term == dt.timedelta(hours=1)


def test_compact_by_a_store_which_has_read_every_file(store, tmp_path):
    nodes = [Node(name=name) for name in "abc"]
    for node in nodes:
        node.write(store)
    # So that it has each file's schema already
    assert [Node.read(store, name=node.name) for node in nodes] == nodes

    store.compact()
    assert len(data_files(tmp_path / "Node")) == 1
    assert [Node.read(store, name=node.name) for node in nodes] == nodes


def test_parquet_files_of_another_writer_are_read_and_merged(tmp_path):
    store = FSStore(f"file://{tmp_path}")
    nodes = [Node(name=name) for name in "ab"]
    for node in nodes:
        node.write(store)
    # As another writer leaves them: without pyarrow's note of the schema
    for file in data_files(tmp_path / "Node"):
        pq.write_table(pq.read_table(file), file, store_schema=False)
        assert b"ARROW:schema" not in (pq.read_metadata(file).metadata or {})

    fresh = FSStore(f"file://{tmp_path}")
    assert [Node.read(fresh, name=node.name) for node in nodes] == nodes
    fresh.compact()
    assert len(data_files(tmp_path / "Node")) == 1
    assert [Node.read(fresh, name=node.name) for node in nodes] == nodes
    Node(name="c").write(fresh)


def test_a_file_is_written_under_another_name_until_it_is_whole(
    store, tmp_path, monkeypatch
):
    replace = module.os.replace

    def failing(source, target):
        raise OSError("Disk full")

    monkeypatch.setattr(module.os, "replace", failing)
    with pytest.raises(OSError, match="Disk full"):
        Node(name="a").write(store)
    # What was written is not under a name which a read lists
    assert all(p.suffix == ".tmp" for p in tmp_path.rglob("*") if p.is_file())
    monkeypatch.setattr(module.os, "replace", replace)
    with pytest.raises(UnknownObjectError):
        Node.read(store, name="a")
    Node(name="a").write(store)
    assert Node.read(store, name="a") == Node(name="a")


@dataclass(frozen=True, kw_only=True)
class Polygon(Identifiable):
    name: IdField[str]
    sides: int = 0


@dataclass(frozen=True, kw_only=True)
class PolygonChanged(Identifiable):
    name: IdField[str]
    sides: str = ""


registry.register("Polygon", Polygon)


def test_a_redefined_type_is_compared_afresh_with_a_file_already_read(
    tmp_path, redefine
):
    store = FSStore(f"file://{tmp_path}")
    Polygon(name="a", sides=3).write(store)
    assert Polygon.read(store, name="a").sides == 3

    # As a class is redefined in a notebook: to the store which has read the file with it as it was
    redefine(Polygon, PolygonChanged)
    with pytest.raises(IncompatibleSchemaError, match="_data.sides is string"):
        PolygonChanged.read(store, name="a")


def test_compact_merges_only_parquet_files_of_one_schema(store, redefine, tmp_path):
    for name in ("old", "older"):
        EvolvingBefore(name=name).write(store)
    redefine(EvolvingBefore, Evolving)
    for name in ("new", "newer"):
        Evolving(name=name, added=1).write(store)

    store.compact()
    # What a Parquet file lacks is told by its schema, and what a record of JSON lacks by the record
    parquet = store.record_format is RecordFormat.Parquet
    assert len(data_files(tmp_path / "EvolvingBefore")) == (2 if parquet else 1)
    fresh = FSStore(f"file://{tmp_path}", record_format=store.record_format)
    for reader in (store, fresh):
        assert Evolving.read(reader, name="old") == Evolving(name="old", added=7)
        assert Evolving.read(reader, name="new") == Evolving(name="new", added=1)


def test_compact_leaves_files_which_are_big_enough(store, tmp_path, monkeypatch):
    for name in "ab":
        Counterparty(name=name).write(store)
    files = data_files(tmp_path / "Counterparty")
    monkeypatch.setattr(module, "_COMPACTED", min(f.stat().st_size for f in files))
    store.compact()
    assert data_files(tmp_path / "Counterparty") == files


def test_read_is_made_again_if_a_file_has_gone(tmp_path, monkeypatch):
    # As when files are merged, and deleted, between a read listing them and reading them
    store = FSStore(f"file://{tmp_path}")
    Counterparty(name="Acme").write(store)
    source, sources = store._source, []

    def listed(typ):
        sources.append(source(typ))
        gone = [str(tmp_path / "Counterparty" / "gone.parquet")]
        return gone if len(sources) == 1 else sources[-1]

    monkeypatch.setattr(store, "_source", listed)
    assert Counterparty.read(store, name="Acme") == Counterparty(name="Acme")
    assert len(sources) == 2

    # Once: one which cannot be read still raises
    monkeypatch.setattr(store, "_source", lambda typ: [str(tmp_path / "gone.parquet")])
    with pytest.raises(duckdb.IOException):
        Counterparty.read(store, name="Acme")
