import datetime as dt
from collections.abc import Callable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Literal, TypedDict

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from pyrsistable import (
    DiscriminatedUnion,
    FSStore,
    Identifiable,
    IdField,
    Reference,
    TypeRegistry,
    UnionStore,
    explorer_service,
)
from pyrsistable.events import Amended, Event, Timelined
from pyrsistable.explorer import StoreExplorer
from pyrsistable.explorer_model import (
    LATEST,
    AsOf,
    EventKind,
    Filter,
    Kind,
    Op,
    Query,
    Sort,
)
from pyrsistable.explorer_service import create_app
from pyrsistable.fs_store import RecordFormat
from pyrsistable.persistable_store import PersistableStore
from pyrsistable.persistable_store_base import PersistableStoreBase
from pyrsistable.sql_store import SQLStore


class BTier(Enum):
    GOLD = "gold"
    BASE = "base"


@dataclass(frozen=True)
class BContact:
    email: str
    phone: str | None = None


@dataclass(frozen=True)
class BAddress(Identifiable):
    code: IdField[str]
    city: str


@dataclass(frozen=True)
class BCompany(Identifiable):
    name: IdField[str]


@dataclass(frozen=True)
class BCustomer(Identifiable):
    name: IdField[str]
    address: Reference[BAddress]
    balance: Decimal
    since: dt.date | None = None
    tier: BTier = BTier.BASE
    kind: Literal["person", "firm"] = "person"
    contact: BContact = BContact(email="none")
    tags: tuple[str, ...] = ()
    scores: dict[str, int] = field(default_factory=dict)
    employer: DiscriminatedUnion[BCompany, BAddress] | None = None
    visits: int = 0
    weight: float = 0.0
    active: bool = True
    seen: dt.datetime | None = None
    opens: dt.time | None = None
    pair: tuple[int, str] = (0, "")
    nicknames: list[str] = field(default_factory=list)
    aliases: Sequence[str] = ()
    groups: AbstractSet[str] = frozenset()


@dataclass(frozen=True)
class BUnregistered(Identifiable):
    name: IdField[str]


@dataclass(frozen=True)
class BLoose(Identifiable):
    name: IdField[str]
    other: Reference[BUnregistered] | None = None


class BCalendarState(TypedDict, total=False):
    holidays: dict[dt.date, str]
    name: str


class BCalendar(Timelined[BCalendarState]): ...


class BRenamed(Amended):
    """An event made from one of the library's"""


@dataclass(frozen=True, kw_only=True)
class BMarked(Event):
    """An event of our own"""

    mark: str


for _typ in (BAddress, BCompany, BCustomer, BCalendar, BLoose, BRenamed, BMarked):
    TypeRegistry().register(_typ.__name__, _typ)

LONDON, PARIS = (
    BAddress(code="EC1", city="London"),
    BAddress(code="75001", city="Paris"),
)
BOXING, CHRISTMAS = dt.date(2022, 12, 26), dt.date(2022, 12, 25)


@pytest.fixture(params=["Parquet", "Json", "SQLite"])
def layer(request, tmp_path) -> Iterator[Callable[[str], PersistableStoreBase]]:
    engines = []

    def make(name: str) -> PersistableStoreBase:
        if request.param == "SQLite":
            engines.append(create_engine(f"sqlite:///{tmp_path}/{name}.db"))
            return SQLStore(engines[-1])
        return FSStore(
            f"file://{tmp_path}/{name}", record_format=RecordFormat[request.param]
        )

    yield make
    for engine in engines:
        engine.dispose()


@pytest.fixture
def store(layer) -> PersistableStore:
    """Three customers in a back store, one of them changed in our own store in front of it. And a calendar"""
    back = layer("back")
    for name, balance, since, address in (
        ("ann", "9", dt.date(2020, 1, 1), LONDON),
        ("bob", "10", dt.date(2021, 1, 1), LONDON),
        ("cat", "2.5", None, PARIS),
    ):
        BCustomer(
            name=name, address=address, balance=Decimal(balance), since=since
        ).write(back)
    union = UnionStore(layer("front"), back)
    BCustomer(
        name="bob",
        address=PARIS,
        balance=Decimal(11),
        tier=BTier.GOLD,
        tags=("vip",),
        contact=BContact(email="bob@example.com"),
    ).write(union)
    timeline = BCalendar(name="XLON").timeline(union)
    timeline.create({"holidays": {BOXING: "Boxing Day"}})
    return union


@pytest.fixture
def explorer(store) -> StoreExplorer:
    return StoreExplorer(store)


def names(page) -> list[str]:
    return [row.values["name"] for row in page.rows]


def test_types_are_those_registered_but_the_librarys_own(explorer):
    types = {t.name: t for t in explorer.types()}
    assert {"BAddress", "BCustomer", "BCalendar"} <= types.keys()
    assert not {"EventCreated", "EventTimeline", "BCalendarState"} & types.keys()
    assert types["BCalendar"].states == ("BCalendarState",)
    assert types["BCustomer"].states == ()


def test_schema_describes_each_field(explorer):
    columns = {c.name: c for c in explorer.schema("BCustomer").columns}
    kinds = {name: c.type.kind for name, c in columns.items()}
    assert kinds == {
        "name": Kind.TEXT,
        "address": Kind.REFERENCE,
        "balance": Kind.DECIMAL,
        "since": Kind.DATE,
        "tier": Kind.TEXT,
        "kind": Kind.TEXT,
        "contact": Kind.STRUCT,
        "tags": Kind.LIST,
        "scores": Kind.MAP,
        "employer": Kind.OTHER,
        "visits": Kind.INTEGER,
        "weight": Kind.NUMBER,
        "active": Kind.BOOLEAN,
        "seen": Kind.DATETIME,
        "opens": Kind.TIME,
        "pair": Kind.OTHER,
        "nicknames": Kind.LIST,
        "aliases": Kind.LIST,
        "groups": Kind.LIST,
    }
    assert columns["name"].identifies and not columns["balance"].identifies
    assert columns["address"].type.refers_to == ("BAddress",)
    assert columns["since"].type.optional and not columns["balance"].type.optional
    assert [f.name for f in columns["contact"].type.fields] == ["email", "phone"]
    assert columns["tags"].type.items == columns["name"].type
    scores = columns["scores"].type
    assert scores.keys and scores.items
    assert (scores.keys.kind, scores.items.kind) == (Kind.TEXT, Kind.INTEGER)

    with pytest.raises(LookupError, match="No type is registered as Nothing"):
        explorer.schema("Nothing")
    # A reference to a type which is not registered does not say what it refers to
    other = explorer.schema("BLoose").columns[1].type
    assert (other.kind, other.refers_to, other.optional) == (Kind.REFERENCE, (), True)


def test_schema_of_a_timelined_type_has_a_column_for_each_state(explorer):
    schema = explorer.schema("BCalendar")
    assert schema.states == ("BCalendarState",)
    name, state = schema.columns
    assert name.identifies and not name.state
    assert state.name == "BCalendarState" and state.state
    assert state.type.kind is Kind.STRUCT
    holidays = state.type.fields[0].type
    assert holidays.keys and holidays.keys.kind is Kind.DATE


def test_objects_are_as_they_currently_are(explorer, store):
    page = explorer.objects("BCustomer")
    assert page.total == 3 and sorted(names(page)) == ["ann", "bob", "cat"]
    rows = {row.values["name"]: row for row in page.rows}
    # Our own copy of bob is in front of the back store's
    bob = rows["bob"]
    assert Decimal(str(bob.values["balance"])) == 11
    assert bob.values["tier"] == "gold" and bob.values["tags"] == ["vip"]
    assert bob.values["contact"] == {"email": "bob@example.com", "phone": None}
    assert bob.values["since"] is None and rows["ann"].values["since"] == "2020-01-01"
    # A reference is the id of the object referred to
    assert bob.values["address"] == str(PARIS.object_id)
    assert bob.object_id == str(BCustomer.read(store, name="bob").object_id)
    assert bob.version.user and bob.version.host and not bob.version.deleted
    assert bob.version.entry_time == bob.version.effective_time
    # The entry time is filled in, for reading further pages
    assert page.as_of.entry_time and page.as_of.effective_time is None


def test_objects_filtered_sorted_and_paged(explorer):
    def found(*filters: Filter, sort: tuple[Sort, ...] = (), **more) -> list[str]:
        # By name, unless the test sorts: otherwise they are in order of id
        sort = sort or (Sort(path=("name",)),)
        return names(
            explorer.objects("BCustomer", Query(filters=filters, sort=sort, **more))
        )

    by_balance = (Sort(path=("balance",)),)
    # Decimals sort as numbers, not as text
    assert found(sort=by_balance) == ["cat", "ann", "bob"]
    assert found(sort=(Sort(path=("balance",), descending=True),)) == [
        "bob",
        "ann",
        "cat",
    ]
    # What cannot be compared matches nothing: here text which is no number, with a Decimal
    assert found(Filter(path=("balance",), op=Op.GREATER, value="abc")) == []
    assert found(Filter(path=("balance",), op=Op.ONE_OF, value=["abc", "10"])) == []
    # Nulls are last, either way
    assert found(sort=(Sort(path=("since",)),))[0] == "ann"
    assert found(sort=(Sort(path=("since",), descending=True),))[0] == "ann"
    # By the first sort, then the second
    assert found(
        sort=(Sort(path=("tier",)), Sort(path=("name",), descending=True))
    ) == [
        "cat",
        "ann",
        "bob",
    ]
    assert found(sort=(Sort(path=("contact", "email")),))[0] == "bob"
    # Nested values sort by their text, which at least puts equal ones together
    assert found(sort=(Sort(path=("tags",)),))[0] == "bob"

    assert found(Filter(path=("balance",), op=Op.GREATER, value="9")) == ["bob"]
    assert found(Filter(path=("balance",), op=Op.GREATER_OR_EQUAL, value=9)) == [
        "ann",
        "bob",
    ]
    assert found(Filter(path=("balance",), op=Op.LESS, value="9.0")) == ["cat"]
    assert found(Filter(path=("balance",), op=Op.LESS_OR_EQUAL, value="9.0")) == [
        "ann",
        "cat",
    ]
    assert found(Filter(path=("balance",), op=Op.EQUALS, value="2.50")) == ["cat"]
    assert found(Filter(path=("name",), op=Op.NOT_EQUALS, value="ann")) == [
        "bob",
        "cat",
    ]
    assert found(Filter(path=("name",), op=Op.ONE_OF, value=["ann", "cat"])) == [
        "ann",
        "cat",
    ]
    assert found(Filter(path=("name",), op=Op.ONE_OF, value="ann")) == []
    assert found(Filter(path=("name",), op=Op.CONTAINS, value="A")) == ["ann", "cat"]
    assert found(Filter(path=("tags",), op=Op.CONTAINS, value="vip")) == ["bob"]
    assert found(Filter(path=("visits",), op=Op.CONTAINS, value=0)) == []
    assert found(Filter(path=("since",), op=Op.IS_NULL)) == ["bob", "cat"]
    assert found(Filter(path=("since",), op=Op.LESS, value="2020-06-01")) == ["ann"]
    assert found(Filter(path=("since",), op=Op.NOT_EQUALS, value="2020-01-01")) == [
        "bob",
        "cat",
    ]
    assert found(Filter(path=("contact", "email"), op=Op.CONTAINS, value="@")) == [
        "bob"
    ]
    assert found(
        Filter(path=("address",), op=Op.EQUALS, value=str(LONDON.object_id))
    ) == ["ann"]
    # Every filter must be met. Comparing things that cannot be compared finds nothing
    assert found(
        Filter(path=("name",), op=Op.NOT_EQUALS, value="ann"),
        Filter(path=("tier",), op=Op.EQUALS, value="base"),
    ) == ["cat"]
    assert found(Filter(path=("name",), op=Op.LESS, value=3)) == []
    assert found(Filter(path=("name", "nothing"), op=Op.IS_NULL)) == [
        "ann",
        "bob",
        "cat",
    ]

    first = explorer.objects("BCustomer", Query(sort=by_balance, limit=2))
    assert (names(first), first.total) == (["cat", "ann"], 3)
    rest = explorer.objects(
        "BCustomer", Query(sort=by_balance, limit=2, offset=2, as_of=first.as_of)
    )
    assert (names(rest), rest.total, rest.as_of) == (["bob"], 3, first.as_of)

    with pytest.raises(NotImplementedError):
        explorer.objects("BCustomer", Query(deleted=True))


def test_later_pages_are_as_of_the_first(explorer, store):
    first = explorer.objects("BCustomer", Query(limit=1))
    BCustomer(name="dan", address=LONDON, balance=Decimal(1)).write(store)
    assert explorer.objects("BCustomer").total == 4
    assert explorer.objects("BCustomer", Query(as_of=first.as_of)).total == 3


def test_read_follows_a_reference(explorer):
    bob = explorer.objects("BCustomer", Query(sort=(Sort(path=("name",)),))).rows[1]
    address = explorer.read(str(bob.values["address"]))
    assert (address.type_name, address.timelines) == ("BAddress", ())
    assert address.values == {"code": "75001", "city": "Paris"}
    assert address.object_id == bob.values["address"]

    for missing in ("BAddress/nothing", "Nothing/x", "nothing"):
        with pytest.raises(LookupError, match=f"There is no object {missing}"):
            explorer.read(missing)
    # As of before it was written, it is not there. Before either store's copy was: the one read is the front
    # store's, which was written after the back store's, by however long the set-up took
    before = AsOf(entry_time=dt.datetime(2000, 1, 1, tzinfo=dt.UTC))
    with pytest.raises(LookupError):
        explorer.read(address.object_id, before)


def test_history_is_every_version_newest_first(explorer, store):
    bob = BCustomer.read(store, name="bob")
    object_id = str(bob.object_id)
    bob.del_(store)
    ours, deleted, theirs = (
        explorer.history(object_id)[1],
        explorer.history(object_id)[0],
        explorer.history(object_id)[2],
    )
    assert len(explorer.history(object_id)) == 3
    assert deleted.version.deleted and deleted.changed == ()
    assert not ours.version.deleted and not theirs.version.deleted
    assert deleted.version.entry_time > ours.version.entry_time
    assert ours.version.entry_time > theirs.version.entry_time
    # Ours changed these from the back store's version, which is the first and so changed nothing
    assert set(ours.changed) == {
        "address",
        "balance",
        "since",
        "tier",
        "contact",
        "tags",
    }
    assert theirs.changed == ()
    assert theirs.values["tier"] == "base" and ours.values["tier"] == "gold"
    # As when reading from a UnionStore, the back store's copy is found once ours is deleted
    assert explorer.read(object_id).values["tier"] == "base"

    # A deleted object can still be read: its version says that it is deleted. It is not listed
    dan = BCustomer(name="dan", address=LONDON, balance=Decimal(1))
    dan.write(store)
    dan.del_(store)
    assert explorer.read(str(dan.object_id)).version.deleted
    assert "dan" not in names(explorer.objects("BCustomer"))

    with pytest.raises(LookupError):
        explorer.history("BCustomer/nothing")


def test_timelined_objects_show_their_states(explorer, store):
    calendar = BCalendar(name="XLON")
    timeline = calendar.timeline(store)
    amended = timeline.amend({"holidays": {CHRISTMAS: "Christmas Day"}, "name": "A"})
    removed = timeline.remove(("holidays", CHRISTMAS))
    # One which has events in both stores of the union
    BCalendar("XNYS").timeline(store.layers[-1]).create({})
    newest = BCalendar("XNYS").timeline(store).amend({"name": "B"})
    object_id = str(calendar.object_id)

    state = {"holidays": {"2022-12-26": "Boxing Day"}, "name": "A"}
    page = explorer.objects("BCalendar", Query(sort=(Sort(path=("name",)),)))
    assert [row.values for row in page.rows] == [
        {"name": "XLON", "BCalendarState": state},
        {"name": "XNYS", "BCalendarState": {"name": "B"}},
    ]
    # A query may filter and sort on what is in a state
    by_state = Query(
        filters=(Filter(path=("BCalendarState", "name"), op=Op.EQUALS, value="B"),),
        sort=(Sort(path=("BCalendarState", "holidays", "2022-12-26")),),
    )
    assert names(explorer.objects("BCalendar", by_state)) == ["XNYS"]

    # The calendars are not stored. They are those which have events, each with the time and the writer of its last
    assert object_id == "BCalendar/XLON"
    assert [row.object_id for row in page.rows] == ["BCalendar/XLON", "BCalendar/XNYS"]
    assert page.rows[0].version.entry_time == removed.object_entry_time
    assert page.rows[0].version.user and not page.rows[0].version.deleted
    assert page.rows[1].version.entry_time == newest.object_entry_time

    read = explorer.read(object_id)
    assert read.timelines == ("BCalendarState",)
    assert read.values == {"name": "XLON", "BCalendarState": state}
    assert read.version == page.rows[0].version
    # As of before it had any, there is no such calendar
    earliest = AsOf(entry_time=dt.datetime(2000, 1, 1, tzinfo=dt.UTC))
    assert explorer.objects("BCalendar", Query(as_of=earliest)).rows == ()
    for unknown in (object_id, "BCalendar/Nowhere"):
        with pytest.raises(LookupError, match="There is no object"):
            explorer.read(unknown, earliest)
    # It has no versions of its own: what has changed is in its timeline
    (only,) = explorer.history(object_id)
    assert (only.values, only.changed, only.version) == (
        {"name": "XLON"},
        (),
        read.version,
    )

    found = explorer.timeline(object_id, "BCalendarState")
    assert (found.object_id, found.of, found.state, found.cancelled) == (
        object_id,
        "BCalendarState",
        state,
        False,
    )
    created, was_amended, was_removed = found.events
    assert [e.kind for e in found.events] == [
        EventKind.CREATED,
        EventKind.AMENDED,
        EventKind.REMOVED,
    ]
    assert [e.number for e in found.events] == [1, 2, 3]
    assert created.state == {"holidays": {"2022-12-26": "Boxing Day"}}
    assert was_amended.object_id == str(amended.object_id)
    assert was_removed.paths == (("holidays", "2022-12-25"),)
    assert all(e.active and e.version.user for e in found.events)

    timeline.delete(removed)
    cancel = timeline.cancel()
    found = explorer.timeline(object_id, "BCalendarState")
    assert found.cancelled and found.state["holidays"].keys() == {  # pyright: ignore
        "2022-12-25",
        "2022-12-26",
    }
    assert [(e.kind, e.active) for e in found.events[2:]] == [
        (EventKind.REMOVED, False),
        (EventKind.DELETED, False),
        (EventKind.CANCELLED, True),
    ]
    assert found.events[3].deletes == str(removed.object_id)
    # As it was before the cancellation
    entry_time = cancel.object_entry_time
    assert entry_time
    before = AsOf(entry_time=entry_time - dt.timedelta(microseconds=1))
    assert not explorer.timeline(object_id, "BCalendarState", before).cancelled
    assert len(explorer.timeline(object_id, "BCalendarState", before).events) == 4

    with pytest.raises(LookupError, match="has no Nothing"):
        explorer.timeline(object_id, "Nothing")
    with pytest.raises(LookupError):
        explorer.timeline(str(LONDON.object_id), "BCalendarState")


def test_kinds_of_events_of_our_own(explorer, store):
    """One made from an event of the library's is shown as that. Any other is custom"""
    timeline = BCalendar(name="XKRX").timeline(store)
    timeline.create({"name": "Korea"})
    timeline.add(BRenamed(state={"name": "Korea Exchange"}))
    timeline.add(BMarked(mark="Checked"))
    found = explorer.timeline(str(BCalendar(name="XKRX").object_id), "BCalendarState")
    assert [e.kind for e in found.events] == [
        EventKind.CREATED,
        EventKind.AMENDED,
        EventKind.CUSTOM,
    ]
    assert found.state == {"name": "Korea Exchange"}
    # Nor are their classes among the types shown
    assert not {"BRenamed", "BMarked"} & {t.name for t in explorer.types()}


def test_events_are_read_together(explorer, store, monkeypatch):
    """Not once for each object listed, nor more than once for a timeline"""
    for name in ("XNYS", "XPAR", "XTKS"):
        BCalendar(name=name).timeline(store).create({"name": name})
    listed = len(explorer.objects("BCalendar").rows)
    assert listed >= 3

    asked = []

    def counting(layer):
        events = layer._events

        def counted(*args):
            asked.append(layer)
            return events(*args)

        return counted

    for layer in store.layers:
        monkeypatch.setattr(layer, "_events", counting(layer))

    def of_events() -> int:
        found = len(asked)
        asked.clear()
        return found

    # Each store is asked three times for the calendars of a page, however many they are: for which there are, for
    # the events which decide which others count, then for the states
    assert len(explorer.objects("BCalendar").rows) == listed
    assert of_events() == 3 * len(store.layers)
    explorer.read(str(BCalendar(name="XNYS").object_id))
    assert of_events() == 3 * len(store.layers)
    # And twice for a timeline: for whether there is such a calendar, then for the events
    explorer.timeline(str(BCalendar(name="XNYS").object_id), "BCalendarState")
    assert of_events() == 2 * len(store.layers)


def test_a_store_which_does_not_give_its_records(explorer):
    with pytest.raises(NotImplementedError, match="does not give its records"):
        PersistableStore().read_records([LONDON.object_id])
    with pytest.raises(NotImplementedError, match="does not give its records"):
        PersistableStore().read_versions([LONDON.object_id])


def test_service_answers_each_request(explorer, tmp_path):
    (tmp_path / "viewer").mkdir()
    (tmp_path / "viewer" / "index.html").write_text("<p>The viewer</p>")
    client = TestClient(create_app(explorer, tmp_path / "viewer"))

    types = client.get("/api/types").json()
    assert {"name": "BCalendar", "states": ["BCalendarState"]} in types
    schema = client.get("/api/types/BCustomer").json()
    assert schema["columns"][0] == {
        "name": "name",
        "type": {
            "kind": "text",
            "optional": False,
            "refers_to": [],
            "fields": [],
            "items": None,
            "keys": None,
        },
        "identifies": True,
        "state": False,
        "queryable": True,
    }

    page = client.post("/api/types/BCustomer/objects").json()
    assert page["total"] == 3
    query = {
        "filters": [{"path": ["tier"], "op": "equals", "value": "gold"}],
        "sort": [{"path": ["name"], "descending": True}],
        "as_of": page["as_of"],
    }
    page = client.post("/api/types/BCustomer/objects", json=query).json()
    (bob,) = page["rows"]
    assert bob["values"]["name"] == "bob" and bob["version"]["user"]

    address = client.get("/api/object", params={"id": bob["values"]["address"]})
    assert address.json()["values"]["city"] == "Paris"
    as_of = {"id": bob["object_id"], "entry_time": "2000-01-01T00:00:00Z"}
    assert client.get("/api/object", params=as_of).status_code == 404
    history = client.get("/api/object/history", params={"id": bob["object_id"]})
    assert [len(v["changed"]) for v in history.json()] == [6, 0]

    calendar = client.post("/api/types/BCalendar/objects").json()["rows"][0]
    params = {"id": calendar["object_id"], "of": "BCalendarState"}
    timeline = client.get("/api/object/timeline", params=params).json()
    assert timeline["state"] == calendar["values"]["BCalendarState"]
    assert [e["kind"] for e in timeline["events"]] == ["created"]
    params["effective_time"] = "2000-01-01T00:00:00Z"
    assert client.get("/api/object/timeline", params=params).json()["events"] == []

    missing = client.get("/api/types/Nothing")
    assert (missing.status_code, missing.json()) == (
        404,
        {"detail": "No type is registered as Nothing"},
    )
    unsupported = client.post("/api/types/BCustomer/objects", json={"deleted": True})
    assert unsupported.status_code == 501
    assert client.get("/").text == "<p>The viewer</p>"
    # The shapes are described, for a viewer's types to be generated from
    assert "Page" in client.get("/openapi.json").json()["components"]["schemas"]


def test_serve_runs_the_service_for_a_store(store, monkeypatch):
    ran = {}
    monkeypatch.setattr(
        "uvicorn.run", lambda app, host, port: ran.update(app=app, at=(host, port))
    )
    explorer_service.serve(store, port=8123)
    assert ran["at"] == ("127.0.0.1", 8123)
    assert TestClient(ran["app"]).get("/api/types").status_code == 200
    assert LATEST == AsOf()
