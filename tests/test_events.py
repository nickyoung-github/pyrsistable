"""Event-sourced objects, in a single store and in a union of stores. Run against each kind of store that supports
queries."""

import datetime as dt
import json
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, Required, TypedDict, assert_type, cast
from uuid import UUID, uuid4

import duckdb
import pyarrow as pa
import pytest
import sqlalchemy as sa
from conftest import POSTGRES_URL
from models import registry
from pydantic import ValidationError
from pydantic_addons import DiscriminatedUnion
from sqlalchemy import create_engine
from sqlalchemy.schema import CreateSchema, DropSchema

from pyrsistable import (
    FSStore,
    Identifiable,
    IdField,
    IncompatibleSchemaError,
    PersistableId,
    PersistableStoreBase,
    Reference,
    Referent,
    UnionStore,
    Unique,
    WriteConflictError,
    fold,
    persistable_store_base,
)
from pyrsistable.delta_store import DeltaStore
from pyrsistable.event import COLUMNS, Json
from pyrsistable.events import (
    Amended,
    Cancelled,
    Created,
    Deleted,
    Event,
    Removed,
    StoredTimeline,
    Timeline,
    Timelined,
    _active,
    _as_of,
    _recorded_form,
    _state,
    _state_schema,
)
from pyrsistable.explorer import StoreExplorer
from pyrsistable.fs_store import _EVENT_SCHEMA, RecordFormat
from pyrsistable.persistable import Persistable
from pyrsistable.query import duckdb_sql, select
from pyrsistable.sql_store import SQLStore
from pyrsistable.view import View

UTC = dt.UTC


class ECalendarState(TypedDict, total=False):
    holidays: dict[dt.date, str]
    name: str
    note: str | None


class ETerms(TypedDict, total=False):
    price: float
    quantity: float


class EDealState(TypedDict, total=False):
    terms: ETerms
    references: dict[str, str]


class EPosition(TypedDict, total=False):
    quantity: float
    price: float


class EPositionState(TypedDict, total=False):
    positions: dict[str, EPosition]
    lots: list[EPosition]


class ENamed(TypedDict):
    """A state with a required key"""

    name: str


class ECalendar(Timelined[ECalendarState]): ...


class EDeal(Timelined[EDealState, EPositionState, ENamed]): ...


class ESpecialDeal(EDeal): ...


@dataclass(frozen=True, kw_only=True)
class EUpsized(Event):
    """An event of our own: increases the quantity by a share of itself. That depends on the quantity before it, so it
    cannot be said as a value set, and is a step in Python"""

    by: float

    def apply(self, state: dict[str, Any]) -> dict[str, Any]:
        terms = state.get("terms", {})
        return {
            **state,
            "terms": {**terms, "quantity": terms["quantity"] * (1 + self.by)},
        }


@dataclass(frozen=True, kw_only=True)
class EValued(Amended):
    """An amendment with a step of its own after it: notes what the deal is then worth"""

    def apply(self, state: dict[str, Any]) -> dict[str, Any]:
        terms = state["terms"]
        worth = f"{terms['price'] * terms['quantity']:.0f}"
        return {**state, "references": {**state.get("references", {}), "worth": worth}}


@dataclass(frozen=True, kw_only=True)
class ENoted(Event):
    """An event of our own which only sets a value, so needs no step in Python"""

    note: str

    def effects(self):
        yield "set", ("references", "note"), self.note


for _typ in (ECalendar, EDeal, EUpsized, EValued, ENoted):
    registry.register(_typ.__name__, _typ)


class EOddlyNamed(Timelined[ENamed]): ...


@dataclass(frozen=True)
class EById(Timelined[ENamed]):
    name: UUID


@dataclass(frozen=True)
class EHolder(Identifiable):
    key: IdField[str]
    calendar: Reference[ECalendar]
    deals: tuple[Reference[EById], ...] = ()


registry.register("EById", EById)
registry.register("EHolder", EHolder)


@dataclass(frozen=True, kw_only=True)
class EBook(Identifiable):
    name: IdField[str]
    desk: str = ""


@dataclass(frozen=True, kw_only=True)
class EFund(Identifiable):
    name: IdField[str]


class EBookingState(TypedDict, total=False):
    """A state holding references: to objects which are stored, and to one which is only a name"""

    book: Reference[EBook | EFund]
    others: dict[str, Reference[EBook]]
    calendar: Reference[ECalendar]


class EBooking(Timelined[EBookingState]): ...


for _typ in (EBook, EFund, EBooking):
    registry.register(_typ.__name__, _typ)


registry.register("E oddly=named 100%", EOddlyNamed)

XLON = ECalendar(name="XLON")
DEAL = EDeal("GE-10Y")
BOXING, FUNERAL, EASTER = (
    dt.date(2022, 12, 26),
    dt.date(2022, 9, 19),
    dt.date(2023, 4, 10),
)


def on(day: int, hour: int = 9) -> dt.datetime:
    return dt.datetime(2022, 9, day, hour, tzinfo=UTC)


@pytest.fixture(
    params=[
        "Parquet",
        "Json",
        "Delta",
        "SQLite",
        *(["PostgreSQL"] if POSTGRES_URL else []),
    ]
)
def layer(request, tmp_path) -> Iterator[Callable[[str], PersistableStoreBase]]:
    """Returns a function that makes a new, separate store with the given name"""
    engines = []
    schemas = []

    def make(name: str) -> PersistableStoreBase:
        if request.param == "PostgreSQL":
            # In a schema of its own, of the one database
            engine = request.getfixturevalue("postgres_engine")
            schemas.append(f"test_{uuid4().hex}")
            with engine.begin() as conn:
                conn.execute(CreateSchema(schemas[-1]))
            return SQLStore(engine, schema=schemas[-1])
        if request.param == "SQLite":
            engines.append(create_engine(f"sqlite:///{tmp_path}/{name}.db"))
            return SQLStore(engines[-1])
        if request.param == "Json":
            return FSStore(f"file://{tmp_path}/{name}", record_format=RecordFormat.Json)
        kind = DeltaStore if request.param == "Delta" else FSStore
        return kind(f"file://{tmp_path}/{name}")

    yield make
    for engine in engines:
        engine.dispose()
    for schema in schemas:
        with request.getfixturevalue("postgres_engine").begin() as conn:
            conn.execute(DropSchema(schema, cascade=True))


@pytest.fixture
def store(layer) -> PersistableStoreBase:
    return layer("back")


@pytest.fixture
def union(layer, store) -> UnionStore:
    """Our own store in front of `store`"""
    return UnionStore(layer("front"), store)


@pytest.fixture
def theirs(store) -> StoredTimeline[ECalendarState]:
    """The calendar's timeline in the back store, already created"""
    timeline = XLON.timeline(store)
    timeline.create({"holidays": {BOXING: "Boxing Day"}})
    return timeline


@pytest.fixture
def ours(union, theirs) -> StoredTimeline[ECalendarState]:
    """The same timeline, read and written through the union"""
    return XLON.timeline(union)


def numbered(timeline: StoredTimeline) -> list[tuple[int, type[Event]]]:
    return [(e.number, type(e)) for e in timeline.events()]


def test_states_of_a_class(store):
    assert ECalendar.states() == (ECalendarState,)
    assert ESpecialDeal.states() == (EDealState, EPositionState, ENamed)
    assert isinstance(vars(Timelined)["timeline"], type(EDeal.timeline))

    # timeline(store) is for the first state, timeline[X](store) for state X, and type checkers know which
    assert_type(XLON.timeline(store), StoredTimeline[ECalendarState])
    assert_type(DEAL.timeline(store), StoredTimeline[EDealState])
    assert_type(DEAL.timeline[EPositionState](store), StoredTimeline[EPositionState])
    assert DEAL.timeline(store) == StoredTimeline(DEAL, EDealState, store)
    assert DEAL.timeline[EPositionState](store) == StoredTimeline(
        DEAL, EPositionState, store
    )
    assert str(DEAL.timeline(store)) == f"EDealState of {DEAL}"

    with pytest.raises(TypeError, match="EDeal has no ECalendarState"):
        DEAL.timeline[ECalendarState]

    class Bare(Timelined): ...

    with pytest.raises(TypeError, match="Bare is not declared with its states"):
        Bare(name="a").timeline(store)

    class OfDict(Timelined[dict[str, int]]): ...

    with pytest.raises(TypeError, match="The states of OfDict are not TypedDicts"):
        OfDict(name="a").timeline(store)


def test_an_object_is_only_a_name_and_is_not_stored(store):
    """Nothing is written of it but its events, which name it"""
    assert isinstance(DEAL, Referent) and issubclass(Identifiable, Referent)
    assert DEAL.name == "GE-10Y" and DEAL == EDeal("GE-10Y") != ESpecialDeal("GE-10Y")
    # Its id is its class's registered name and its name, as it is: not a hash of it
    assert str(DEAL.object_id) == "EDeal/GE-10Y"
    assert EDeal._of_id(PersistableId.parse("EDeal/GE-10Y")) == DEAL
    # A name cannot have a "/", as an id is read back by its last one
    with pytest.raises(ValueError, match="'a/b' has a \"/\", which a name cannot"):
        EDeal("a/b")
    # A name may be a UUID, and is one again in an object made from an id, if its class says so
    by_id = EById(UUID(int=7))
    assert EById._of_id(PersistableId.parse(str(by_id.object_id))) == by_id

    timeline = DEAL.timeline(store)
    created = timeline.create({"terms": {"price": 98.5}})
    assert created.timeline == Timeline("EDeal", "GE-10Y", "EDealState")
    assert created.timeline_type == "EDeal"
    assert store.read([DEAL.object_id]) == {}
    # It is not a Persistable, so has none of a stored object's methods, and a store refuses it
    assert not isinstance(DEAL, Persistable) and not hasattr(DEAL, "write")
    with pytest.raises(TypeError, match="EDeal is not a Persistable"):
        store.write([DEAL])  # pyright: ignore[reportArgumentType]
    # The timelines of one object are apart, as are those of objects of the same name and another class
    assert DEAL.timeline[EPositionState](store).events() == []
    assert EOddlyNamed("GE-10Y").timeline(store).events() == []


def test_a_reference_to_an_object_is_its_id(store):
    """The object is made again from the id, as there is nothing stored to read"""
    holder = EHolder(key="a", calendar=XLON, deals=(EById(UUID(int=7)),))
    store.write([holder])
    assert store.read([XLON.object_id]) == {}
    read = EHolder.read(store, key="a")
    assert read == holder and read.calendar.timeline(store).events() == []
    assert isinstance(read.deals[0].name, UUID)
    # Nor is it among what the holder is recorded as referencing, which a read would then look for
    assert not store.read_records([holder.object_id])[holder.object_id]._references

    # A query compares the reference with an object, as with any other. There are no fields of it to query
    assert store.exec(select(EHolder).where(EHolder.c.calendar == XLON)) == [holder]
    assert (
        store.exec(select(EHolder).where(EHolder.c.calendar == ECalendar("XPAR"))) == []
    )
    with pytest.raises(TypeError, match="is not stored, so has no fields to query"):
        _ = EHolder.c.calendar.name
    # And a viewer is given its id, as it is that of any object referred to
    shown = StoreExplorer(store).read(str(holder.object_id)).values
    assert (shown["calendar"], shown["deals"]) == (
        "ECalendar/XLON",
        [f"EById/{UUID(int=7)}"],
    )


def test_a_reference_in_a_state_is_held_as_its_id(store):
    book, fund = EBook(name="B1", desk="Rates"), EFund(name="F1")
    timeline = EBooking("T1").timeline(store)
    timeline.create(
        EBookingState(book=book, others={"hedge": EBook(name="B2")}, calendar=XLON)
    )
    timeline.amend(EBookingState(book=fund))

    # The rows hold the ids, and the objects are written with the event. One which is only a name is not written
    rows = [r for e in timeline.events() for r in e._rows() if r["action"] == "set"]
    assert [(r["path"], json.loads(r["value"])) for r in rows] == [
        ("book/", str(book.object_id)),
        ("others/hedge/", str(EBook(name="B2").object_id)),
        ("calendar/", "ECalendar/XLON"),
        ("book/", str(fund.object_id)),
    ]
    assert store.read([book.object_id, fund.object_id]) == {
        book.object_id: book,
        fund.object_id: fund,
    }
    assert timeline.state() == EBookingState(
        book=fund, others={"hedge": EBook(name="B2")}, calendar=XLON
    )
    # Recorded as the ids they are held as, whatever they reference
    schema = _state_schema(EBookingState)[1]
    assert {f.name: f.type for f in schema} == {
        "book": pa.string(),
        "others": pa.map_(pa.string(), pa.string(), keys_sorted=True),
        "calendar": pa.string(),
    }


def test_a_state_reads_what_it_references_as_of_its_times(union):
    book = EBook(name="B1", desk="Rates")
    timeline = EBooking("T1").timeline(union)
    timeline.create(EBookingState(book=book))
    before = dt.datetime.now(UTC)

    # A change to the book is a change to the state, but not to the state as we knew it before
    moved = replace(EBook.read(union, name="B1"), desk="Credit")
    union.write([moved])
    assert timeline.state().get("book") == moved
    assert timeline.state(entry_time=before).get("book") == book

    # A copy which differs from the book is written over it, as when writing it
    timeline.amend(EBookingState(book=EBook(name="B1", desk="FX")))
    assert EBook.read(union, name="B1").desk == "FX"

    # A deleted book is still found, as when reading any object which references it
    union.delete([EBook.read(union, name="B1")])
    assert timeline.state().get("book") == EBook(name="B1", desk="FX")


def test_created_amended_and_removed(store):
    timeline = DEAL.timeline(store)
    assert timeline.state() == {} and timeline.events() == []
    for act in (
        lambda: timeline.amend({"terms": {"price": 98.6}}),
        lambda: timeline.remove(("terms",)),
        timeline.cancel,
    ):
        with pytest.raises(ValueError, match="EDealState of .* has not been created"):
            act()

    created = timeline.create(
        {"terms": {"price": 98.5, "quantity": 10e6}, "references": {"ISIN": "US1"}}
    )
    assert isinstance(created, Created) and created.number == 1
    assert created.timeline == Timeline("EDeal", "GE-10Y", "EDealState")
    # The event holds the state it gave, in JSON form
    assert created.state == {
        "terms": {"price": 98.5, "quantity": 10e6},
        "references": {"ISIN": "US1"},
    }
    assert timeline.events() == timeline.active() == [created]
    with pytest.raises(ValueError, match="has already been created"):
        timeline.create({})

    # Amending changes only the keys given, merging nested dicts
    amended = timeline.amend({"terms": {"price": 98.6}, "references": {"CUSIP": "1"}})
    assert isinstance(amended, Amended) and amended.number == 2
    assert timeline.state() == {
        "terms": {"price": 98.6, "quantity": 10e6},
        "references": {"ISIN": "US1", "CUSIP": "1"},
    }
    # With overlay=False the key's value is replaced instead of merged
    timeline.amend({"references": {"SEDOL": "2"}}, overlay=False)
    assert timeline.state().get("references") == {"SEDOL": "2"}

    removed = timeline.remove(("references", "SEDOL"), ("terms", "quantity"))
    assert removed.paths == (("references", "SEDOL"), ("terms", "quantity"))
    assert timeline.state() == {"terms": {"price": 98.6}, "references": {}}
    with pytest.raises(ValueError, match="has no references.SEDOL, terms.price.of"):
        timeline.remove(("references", "SEDOL"), ("terms", "price", "of"))
    for nothing in ((), ((),)):
        with pytest.raises(ValueError, match="Nothing to remove"):
            timeline.remove(*nothing)

    # Restating replaces the whole state
    restated = timeline.create({"terms": {"price": 99.0}}, restate=True)
    assert timeline.state() == {"terms": {"price": 99.0}}
    assert numbered(timeline)[-1] == (5, Created)
    assert timeline.active()[-1] == restated


def test_states_given_are_checked(store):
    timeline = DEAL.timeline(store)
    for unknown in ({"other": 1}, {"terms": {"prce": 98.5}}):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            timeline.create(unknown)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValidationError):
        timeline.create({"terms": {"price": "high"}})  # pyright: ignore[reportArgumentType]
    assert timeline.events() == []

    # Path keys that are not strings (here a date) are stored in their JSON form
    calendar = XLON.timeline(store)
    calendar.create({"holidays": {BOXING: "Boxing Day", FUNERAL: "State Funeral"}})
    assert calendar.remove(("holidays", FUNERAL)).paths == (("holidays", "2022-09-19"),)
    assert calendar.state() == {"holidays": {BOXING: "Boxing Day"}}


def test_deleted_so_what_went_before_stands_again(store):
    timeline = DEAL.timeline(store)
    timeline.create({"terms": {"price": 98.5}})
    amended = timeline.amend({"terms": {"price": 98.6}})
    # Delete the amendment (rather than amending back), then delete that deletion
    deleted = timeline.delete(amended)
    assert deleted.deletes == str(amended.object_id)
    assert timeline.state() == {"terms": {"price": 98.5}}
    assert timeline.events()[1:] == [amended, deleted]
    assert amended not in timeline.active() and deleted not in timeline.active()
    restored = timeline.delete(deleted)
    assert timeline.state() == {"terms": {"price": 98.6}}
    with pytest.raises(ValueError, match="has already been deleted"):
        timeline.delete(deleted)
    timeline.delete(restored)
    assert timeline.state() == {"terms": {"price": 98.5}}

    # Deleting a restating create brings back everything it had replaced
    restated = timeline.create({"references": {"ISIN": "US1"}}, restate=True)
    assert timeline.state() == {"references": {"ISIN": "US1"}}
    timeline.delete(restated)
    assert timeline.state() == {"terms": {"price": 98.5}}

    # An event from another timeline cannot be deleted here
    other = DEAL.timeline[EPositionState](store).create(
        {"positions": {"GE": {"quantity": 10e6}}}
    )
    with pytest.raises(ValueError, match="not part of EDealState"):
        timeline.delete(other)


def test_cancelled(store):
    timeline = DEAL.timeline(store)
    created = timeline.create({"terms": {"price": 98.5}})
    assert not timeline.cancelled()
    cancel = timeline.cancel()
    assert isinstance(cancel, Cancelled)
    # Cancelling does not change the state
    assert timeline.cancelled() and timeline.state() == {"terms": {"price": 98.5}}
    for act in (
        lambda: timeline.amend({"terms": {"price": 98.6}}),
        lambda: timeline.create({}, restate=True),
        lambda: timeline.remove(("terms",)),
        lambda: timeline.delete(created),
        timeline.cancel,
    ):
        with pytest.raises(ValueError, match="EDealState of .* is cancelled"):
            act()

    timeline.delete(cancel)
    assert not timeline.cancelled()
    timeline.amend({"terms": {"price": 98.6}})
    assert timeline.state() == {"terms": {"price": 98.6}}


def test_as_of_an_effective_time(store):
    timeline = DEAL.timeline(store)
    created = timeline.create({"terms": {"price": 98.5}}, effective_time=on(1))
    amended = timeline.amend({"terms": {"price": 98.6}}, effective_time=on(2))
    timeline.delete(amended, effective_time=on(3))
    cancel = timeline.cancel(effective_time=on(4))
    # The effective time is on the event as written, and as read back
    assert (created.object_effective_time, amended.object_effective_time) == (
        on(1),
        on(2),
    )
    assert [e.object_effective_time for e in timeline.events()[:2]] == [on(1), on(2)]

    assert timeline.state(on(1)) == timeline.state(on(3)) == {"terms": {"price": 98.5}}
    assert timeline.state(on(2)) == {"terms": {"price": 98.6}}
    assert timeline.events(on(1, 8)) == []
    assert timeline.active(on(2)) == [created, amended]
    assert not timeline.cancelled(on(3)) and timeline.cancelled(on(4))

    # A backdated event is left out of reads as of before it takes effect. From then on it is applied where it
    # was written, after the events written before it, whatever their effective times
    timeline.delete(cancel, effective_time=on(2))
    assert not timeline.cancelled(on(4)) and not timeline.cancelled()
    timeline.amend({"terms": {"price": 99.0}}, effective_time=on(1, 12))
    assert timeline.state(on(1)) == {"terms": {"price": 98.5}}
    assert timeline.state(on(2)) == timeline.state() == {"terms": {"price": 99.0}}


def test_as_we_knew_it_at_an_entry_time(store):
    timeline = DEAL.timeline(store)
    created = timeline.create({"terms": {"price": 98.5}})
    amended = timeline.amend({"terms": {"price": 98.6}}, effective_time=on(1))
    knew = created.object_entry_time
    assert knew and amended.object_entry_time and amended.object_entry_time > knew
    # Without an effective time given, an event takes effect when it is written
    assert created.object_effective_time == knew

    assert timeline.events(entry_time=knew) == [created]
    assert timeline.state(entry_time=knew) == {"terms": {"price": 98.5}}
    assert timeline.events(entry_time=knew - dt.timedelta(microseconds=1)) == []
    # Both times together: only the amendment was in effect by then, and we did not yet know of it
    assert timeline.events(on(1)) == [amended]
    assert timeline.events(on(1), knew) == []


def test_each_state_has_its_timeline(store):
    terms, positions = DEAL.timeline(store), DEAL.timeline[EPositionState](store)
    terms.create({"terms": {"price": 98.5}})
    positions.create({"positions": {"GE": {"quantity": 10e6, "price": 98.5}}})
    # Amending merges into values held in dicts and lists of TypedDicts too
    positions.amend(
        {
            "positions": {"GE": {"quantity": 12e6}, "IBM": {"price": 1}},
            "lots": [{"quantity": 12e6}],
        }
    )
    terms.cancel()
    assert numbered(terms) == [(1, Created), (2, Cancelled)]
    assert numbered(positions) == [(1, Created), (2, Amended)]
    assert not positions.cancelled() and positions.state() == {
        "positions": {"GE": {"quantity": 12e6, "price": 98.5}, "IBM": {"price": 1}},
        "lots": [{"quantity": 12e6}],
    }
    # Another subject's timeline is unaffected
    assert EDeal("Other").timeline(store).events() == []


def test_what_is_left_is_a_state(store):
    timeline = DEAL.timeline[ENamed](store)
    created = timeline.create({"name": "GE 10 year"})
    # Both of these would leave the state without its required key
    with pytest.raises(ValidationError):
        timeline.remove(("name",))
    with pytest.raises(ValidationError):
        timeline.delete(created)
    assert timeline.events() == [created]


def test_an_empty_dict_merged_in_changes_nothing(store):
    """Whether or not the state already has a dict there: so an amendment does not depend on the state before it"""
    timeline = DEAL.timeline(store)
    timeline.create({"terms": {"price": 98.5}})
    amended = timeline.amend({"terms": {}, "references": {}})
    # The event does not hold them, and is read back as it was written
    assert amended.state == {} and timeline.events()[-1] == amended
    assert timeline.state() == {"terms": {"price": 98.5}}
    # Replacing a key outright is how to empty a dict, or to make an empty one
    timeline.amend({"terms": {}, "references": {}}, overlay=False)
    assert timeline.state() == {"terms": {}, "references": {}}


def test_a_writer_who_has_not_read_the_latest_is_refused(store):
    """A timeline has one event of each number"""
    timeline = DEAL.timeline(store)
    created = timeline.create({"terms": {"price": 98.5}})
    amended = timeline.amend({"terms": {"price": 98.6}})

    # A second writer who read the timeline before the amendment was written gives its event the same number
    with pytest.raises(WriteConflictError, match="Written concurrently"):
        store.write([Cancelled(timeline=created.timeline, number=2)])
    # ...and one who read it before it was created at all
    with pytest.raises(WriteConflictError, match="Written concurrently"):
        store.write([Cancelled(timeline=created.timeline, number=1)])
    assert timeline.events() == [created, amended]
    # Not the same number of another state of the object, nor of another object
    DEAL.timeline[EPositionState](store).create({})
    EDeal("Other").timeline(store).create({})


def test_delta_events_written_at_the_same_moment(tmp_path, monkeypatch):
    """A commit of events is refused if the table has changed since they were checked, and they are checked again"""
    store, other = (DeltaStore(f"file://{tmp_path}/events") for _ in range(2))
    ours, theirs = DEAL.timeline(store), DEAL.timeline(other)
    check = store._check_events
    meanwhile: list[Callable[[], Any]] = []

    def checked(events):
        check(events)
        # What another writer does between our check and our commit
        if meanwhile:
            meanwhile.pop()()

    monkeypatch.setattr(store, "_check_events", checked)

    # The table of events is made by another writer first: ours are then added to it
    meanwhile.append(lambda: EDeal("Other").timeline(other).create({}))
    ours.create({"terms": {"price": 1.0}})
    # An event is added to another timeline: ours is checked again, and written
    meanwhile.append(
        lambda: EDeal("Other").timeline(other).amend({"terms": {"price": 2.0}})
    )
    ours.amend({"terms": {"price": 3.0}})
    assert [e.number for e in ours.events()] == [1, 2]
    # An event is added to our timeline, so with the number of ours: ours is refused
    meanwhile.append(lambda: theirs.amend({"terms": {"price": 4.0}}))
    with pytest.raises(
        WriteConflictError, match="Written concurrently: EDealState of EDeal/GE-10Y.*3"
    ):
        ours.amend({"terms": {"price": 5.0}})
    assert [e.number for e in ours.events()] == [1, 2, 3]
    assert ours.state() == {"terms": {"price": 4.0}}

    # Refused too if the table changes every time it is tried
    def always(events):
        EDeal(uuid4().hex).timeline(other).create({})

    monkeypatch.setattr(store, "_check_events", always)
    with pytest.raises(WriteConflictError, match="written concurrently, 5 times"):
        ours.amend({"terms": {"price": 6.0}})


def test_the_latest_event_wins(theirs, ours, union):
    assert ours.state() == theirs.state() == {"holidays": {BOXING: "Boxing Day"}}
    # Our store has no events yet, and reading does not copy the calendar into it
    assert numbered(ours) == [(1, Created)]

    expected = ours.amend({"holidays": {FUNERAL: "State funeral (expected)"}})
    # Numbered among the events of our own store
    assert expected.number == 1
    assert ours.state()["holidays"][FUNERAL] == "State funeral (expected)"
    assert FUNERAL not in theirs.state()["holidays"]

    # The back store writes later, without knowing about our event. Theirs is the latest, so it wins
    official = theirs.amend({"holidays": {FUNERAL: "Bank Holiday", EASTER: "Easter"}})
    assert ours.state()["holidays"] == {
        BOXING: "Boxing Day",
        FUNERAL: "Bank Holiday",
        EASTER: "Easter",
    }
    assert numbered(ours) == [(1, Created), (1, Amended), (2, Amended)]
    assert ours.events()[1:] == [expected, official]
    # ...until we write again
    ours.amend({"holidays": {FUNERAL: "State funeral"}})
    assert ours.state()["holidays"][FUNERAL] == "State funeral"

    # We can delete one of their events. It has the same number as one of ours, and the right one is deleted
    ours.delete(official)
    assert ours.state()["holidays"] == {
        BOXING: "Boxing Day",
        FUNERAL: "State funeral",
    }
    assert theirs.state()["holidays"][EASTER] == "Easter"

    # We remove a value of theirs, and it is back when they later restate their whole state
    ours.remove(("holidays", BOXING))
    assert BOXING not in ours.state()["holidays"]
    restated = {"holidays": {BOXING: "Boxing Day", EASTER: "Easter Monday"}}
    theirs.create(restated, restate=True)
    assert ours.state() == restated
    # They cancel the timeline, and we can delete their cancellation
    cancel = theirs.cancel()
    assert ours.cancelled()
    ours.delete(cancel)
    assert theirs.cancelled() and not ours.cancelled()


def test_an_event_is_applied_after_those_its_writer_saw(theirs, ours, monkeypatch):
    """However far behind the writer's clock is"""
    last = theirs.events()[-1].object_entry_time
    assert last

    class Behind(dt.datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return dt.datetime(2000, 1, 1, tzinfo=tz)

    clock = SimpleNamespace(**{**vars(dt), "datetime": Behind})
    monkeypatch.setattr(persistable_store_base, "dt", clock)
    named = ours.amend({"name": "Ours"})
    again = ours.amend({"name": "Ours again"})
    assert named.object_entry_time == last + dt.timedelta(microseconds=1)
    assert again.object_entry_time == last + dt.timedelta(microseconds=2)
    assert ours.events()[1:] == [named, again]
    assert ours.state()["name"] == "Ours again"


def test_of_unions_of_unions(layer, theirs, union):
    nearest = UnionStore(layer("nearest"), union)
    middle, front = XLON.timeline(union), XLON.timeline(nearest)
    middle.amend({"name": "Middle"})
    theirs.amend({"name": "Back"})
    front.amend({"name": "Front"})
    assert numbered(front) == [(1, Created), (1, Amended), (2, Amended), (1, Amended)]
    assert theirs.state().get("name") == middle.state().get("name") == "Back"
    assert front.state() == {"holidays": {BOXING: "Boxing Day"}, "name": "Front"}


def test_events_are_stored_as_rows(store):
    """In the store's one table of events: a row for each event, then one for each value it sets or removes"""
    timeline = DEAL.timeline(store)
    created = timeline.create({"terms": {"price": 98.5}, "references": {"a/b": "1"}})
    timeline.amend({"terms": {"quantity": 10e6}})
    removed = timeline.remove(("references", "a/b"))
    timeline.delete(removed)

    def stored(table):
        c = table.c
        return sa.select(
            c.number, c.row, c.kind, c.action, c.path, c.parent, c.value, c.target
        ).order_by(c.number, c.row)

    hashed, schema = _state_schema(EDealState)
    assert store._events(stored, "EDeal") == [
        (1, 0, "EventCreated", "event", None, None, None, None),
        (1, 1, "EventCreated", "remove", "", None, None, None),
        (1, 2, "EventCreated", "set", "terms/price/", None, "98.5", None),
        # A step of a path is followed by /, and one within it is written ~1
        (1, 3, "EventCreated", "set", "references/a~1b/", None, '"1"', None),
        # The schema of the state, as the first event written under it records it
        (1, 4, "EventCreated", "schema", None, None, _recorded_form(schema), None),
        (2, 0, "EventAmended", "event", None, None, None, None),
        (2, 1, "EventAmended", "set", "terms/quantity/", None, "10000000.0", None),
        (3, 0, "EventRemoved", "event", None, None, None, None),
        # With the dict which held what it removes, by which the store knows that the dict is still there
        (3, 1, "EventRemoved", "remove", "references/a~1b/", "references/", None, None),
        (4, 0, "EventDeleted", "withdraw", None, None, None, str(removed.object_id)),
    ]
    assert timeline.state() == created.state | {"terms": {"price": 98.5, "quantity": 10e6}}  # fmt: skip
    # The first row of each event holds the hash of that schema
    assert store._events(
        lambda table: (
            sa.select(table.c.state_schema).where(table.c.row == 0).distinct()
        ),
        "EDeal",
    ) == [(hashed,)]

    # Each row names the class of its subject. A store of files keeps the events of each class in a folder of their
    # own, and reads only that
    XLON.timeline(store).create({"name": "XLON"})

    def subjects(table):
        return sa.select(table.c.timeline_type).distinct()

    assert ("EDeal",) in store._events(subjects, "EDeal")
    if isinstance(store, FSStore):
        assert store._events(subjects, "ECalendar") == [("ECalendar",)]
        assert store._fs.isdir(f"{store._root}/_events/timeline_type=EDeal")
    # No class of event has a table of its own, so a store finds none as it finds other objects
    assert store.read([created.object_id]) == {}
    with pytest.raises(
        TypeError, match="Removed is an event.*delete it from its timeline"
    ):
        store.delete([removed])


def test_events_of_a_class_whose_name_is_not_a_plain_folder_name(union):
    timeline = EOddlyNamed(name="Odd").timeline(union)
    created = timeline.create({"name": "Odd"})
    assert timeline.state() == {"name": "Odd"} and timeline.events() == [created]
    if isinstance(front := union.layers[0], FSStore):
        assert front._fs.isdir(
            f"{front._root}/_events/timeline_type=E%20oddly%3Dnamed%20100%25"
        )


def test_a_state_is_worked_out_by_the_store(theirs, ours, monkeypatch):
    """Its events are not read: each store leaves out the rows which cannot count, and the rest are folded
    together"""
    ours.amend({"holidays": {FUNERAL: "State funeral"}, "name": "Ours"})
    theirs.amend({"holidays": {EASTER: "Easter"}, "name": "Theirs"})
    ours.remove(("holidays", BOXING))
    expected = {
        "holidays": {FUNERAL: "State funeral", EASTER: "Easter"},
        "name": "Theirs",
    }
    read = []
    from_rows = Event._from_rows

    def counted(*args):
        read.append(args)
        return from_rows(*args)

    monkeypatch.setattr(Event, "_from_rows", staticmethod(counted))
    assert ours.state() == expected and not ours.cancelled()
    assert theirs.state()["name"] == "Theirs"
    assert not read

    # Unless an event has a step of its own, which needs the state before it, so the events of every store
    deal = DEAL.timeline(ours.store)
    deal.create({"terms": {"price": 1.0, "quantity": 2.0}})
    assert deal.state() == {"terms": {"price": 1.0, "quantity": 2.0}} and not read
    deal.add(EUpsized(by=0.5))
    read.clear()
    assert deal.state() == {"terms": {"price": 1.0, "quantity": 3.0}}
    assert read


def test_events_of_our_own(store):
    timeline = DEAL.timeline(store)
    with pytest.raises(ValueError, match="has not been created"):
        timeline.add(EUpsized(by=0.1))
    timeline.create({"terms": {"price": 100.0, "quantity": 1000.0}})
    # An event is made with its own fields alone, and has no timeline or number until it is written
    ours = EUpsized(by=0.5)
    assert (ours.number, ours.timeline) == (0, Timeline("", "", ""))
    with pytest.raises(ValueError, match="EUpsized is not in a timeline.*add"):
        store.write([ours])
    upsized = timeline.add(ours)
    assert isinstance(upsized, EUpsized) and upsized.number == 2
    assert upsized.timeline == timeline.timeline and upsized.by == 0.5
    with pytest.raises(ValueError, match="has already been written, as number 2"):
        timeline.add(upsized)
    assert timeline.state() == {"terms": {"price": 100.0, "quantity": 1500.0}}

    # The values set by the events between those with steps of their own are worked out by the store
    timeline.amend({"terms": {"price": 101.0}, "references": {"ISIN": "US1"}})
    noted = timeline.add(ENoted(note="Checked"))
    valued = timeline.add(EValued(state={"terms": {"price": 102.0}}))
    again = timeline.add(EUpsized(by=1.0))
    timeline.remove(("references", "ISIN"))
    assert timeline.state() == {
        "terms": {"price": 102.0, "quantity": 3000.0},
        "references": {"note": "Checked", "worth": "153000"},
    }
    assert timeline.events()[1::2] == [upsized, noted, again]
    assert timeline.events()[4] == valued and valued.state == {
        "terms": {"price": 102.0}
    }
    # A state given to an event of our own is checked as any other is
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        timeline.add(EValued(state={"terms": {"prce": 1.0}}))

    # Deleting one of them, the steps after it are run on the state without it
    timeline.delete(upsized)
    assert timeline.state() == {
        "terms": {"price": 102.0, "quantity": 2000.0},
        "references": {"note": "Checked", "worth": "102000"},
    }
    assert timeline.state(entry_time=noted.object_entry_time or on(1)) == {
        "terms": {"price": 101.0, "quantity": 1500.0},
        "references": {"ISIN": "US1", "note": "Checked"},
    }
    # Restating the state, those before it no longer count
    timeline.create({"terms": {"price": 1.0, "quantity": 1.0}}, restate=True)
    assert timeline.state() == {"terms": {"price": 1.0, "quantity": 1.0}}


def test_events_of_our_own_in_a_union(layer, store, union):
    theirs, ours = DEAL.timeline(store), DEAL.timeline(union)
    theirs.create({"terms": {"price": 100.0, "quantity": 1000.0}})
    theirs.add(EUpsized(by=1.0))
    ours.amend({"terms": {"price": 50.0}})
    ours.add(EValued(state={"references": {"ISIN": "US1"}}))
    # Each step is run on the state of every store as it was when the step was written
    upsized = theirs.add(EUpsized(by=0.5))
    assert ours.state() == {
        "terms": {"price": 50.0, "quantity": 3000.0},
        "references": {"ISIN": "US1", "worth": "100000"},
    }
    ours.add(EValued(state={}))
    assert ours.state().get("references") == {"ISIN": "US1", "worth": "150000"}
    ours.delete(upsized)
    assert ours.state() == {
        "terms": {"price": 50.0, "quantity": 2000.0},
        "references": {"ISIN": "US1", "worth": "100000"},
    }
    assert theirs.state() == {"terms": {"price": 100.0, "quantity": 3000.0}}


def test_deleted_and_restored_as_of_effective_times(store):
    """Which events are deleted is worked out from those in effect, whatever order they were written in"""
    timeline = DEAL.timeline(store)
    timeline.create({"terms": {"price": 98.5}}, effective_time=on(1))
    amended = timeline.amend({"terms": {"price": 98.6}}, effective_time=on(1))
    first = timeline.delete(amended, effective_time=on(1))
    timeline.delete(first, effective_time=on(5))
    second = timeline.delete(amended, effective_time=on(2))
    timeline.delete(second, effective_time=on(3))
    # As of the 4th the first deletion stands, as what deleted it is not yet in effect
    assert timeline.state(on(4)) == {"terms": {"price": 98.5}}
    assert timeline.state(on(5)) == timeline.state() == {"terms": {"price": 98.6}}
    assert timeline.state(on(2)) == {"terms": {"price": 98.5}}


def test_compacted(store):
    if not hasattr(store, "compact"):
        pytest.skip("Of a store of files")
    one, other = DEAL.timeline(store), EDeal("Other").timeline(store)
    for price in (1.0, 2.0, 3.0):
        (one.create if price == 1.0 else one.amend)({"terms": {"price": price}})
        (other.create if price == 1.0 else other.amend)({"terms": {"quantity": price}})
    events = one.events()
    store.compact()
    assert one.state() == {"terms": {"price": 3.0}} and one.events() == events
    assert other.state() == {"terms": {"quantity": 3.0}}
    if type(store) is FSStore:
        # One file of events, a timeline's together
        extension = "parquet" if store.record_format is RecordFormat.Parquet else "json"
        assert len(store._fs.glob(f"{store._root}/_events/*/*.{extension}")) == 1
    if type(store) is FSStore and store.record_format is RecordFormat.Parquet:
        timelines = [
            row[0]
            for row in store._events(
                lambda table: sa.select(table.c.timeline_name), "EDeal"
            )
        ]
        assert timelines == sorted(timelines)
    one.amend({"terms": {"price": 4.0}})
    assert one.state() == {"terms": {"price": 4.0}}


def _some_state(rng: random.Random, full: bool) -> EDealState:
    def given() -> bool:
        return full or rng.random() < 0.35

    state: dict[str, Any] = {}
    if given():
        state["terms"] = rng.choice([{"price": 98.5}, {"quantity": 1e6}, {"price": 99.0, "quantity": 2e6}])  # fmt: skip
    if given():
        state["references"] = {key: "1" for key in rng.sample(["ISIN", "a/b", "x~y"], rng.randrange(0, 3))}  # fmt: skip
    return cast(EDealState, state)


def _paths(state: Any, at: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    if isinstance(state, dict):
        for name, value in state.items():
            yield (*at, name)
            yield from _paths(value, (*at, name))


def test_states_are_as_applying_each_event(store, union):
    """What the stores work out is what applying the events one at a time gives: of many timelines written at
    random, some in the store behind, some through the union, some both"""
    rng = random.Random(1)
    written = []
    for d in range(8):
        deal = EDeal(f"Random {d}")
        for _ in range(rng.randrange(2, 10)):
            timeline = deal.timeline(union if d % 4 and rng.random() < 0.6 else store)
            known, active = timeline.events(), timeline.active()
            created = any(isinstance(e, Created) for e in active)
            choice = rng.random()
            try:
                if not created or choice < 0.1:
                    event = timeline.create(
                        _some_state(rng, rng.random() < 0.7), restate=created
                    )
                elif choice < 0.45:
                    event = timeline.amend(
                        _some_state(rng, False) or {"terms": {"price": 1.0}}
                    )
                elif choice < 0.6:
                    event = timeline.amend(_some_state(rng, False), overlay=False)
                elif choice < 0.8:
                    held = list(_paths(_state(active)))
                    event = timeline.remove(*rng.sample(held, min(len(held), rng.randrange(1, 3))))  # fmt: skip
                else:
                    event = timeline.delete(rng.choice(known))
            except ValueError:
                continue  # Not allowed of the timeline as it stands
            written.append(event)
        ours, theirs = deal.timeline(union), deal.timeline(store)
        assert ours.state() == _state(ours.active())
        assert theirs.state() == _state(theirs.active())

    assert {type(e) for e in written} == {Created, Amended, Removed, Deleted}
    # And as of when each third of them had been written
    for at in (written[len(written) * i // 3].object_entry_time for i in (1, 2)):
        for d in range(8):
            ours = EDeal(f"Random {d}").timeline(union)
            known = ours._read()
            expected = _state(_active(_as_of(known, dt.datetime.max, at)))
            assert ours.state(entry_time=at) == expected


def _random_events(rng: random.Random) -> Iterator[Event]:
    """Events of one timeline, at random, touching values at several depths, some of which are dicts"""
    keys = "abc"

    def path() -> tuple[str, ...]:
        return tuple(rng.choice(keys) for _ in range(rng.randrange(1, 4)))

    def state() -> dict[str, Any]:
        made: dict[str, Any] = {}
        for _ in range(rng.randrange(0, 4)):
            *above, last = path()
            held = made
            for key in above:
                held = (
                    held.setdefault(key, {})
                    if isinstance(held.get(key, {}), dict)
                    else held
                )
            held[last] = rng.choice([1, 2, {}])
        return made

    yield Created(state=state())
    while True:
        choice = rng.random()
        if choice < 0.1:
            yield Created(state=state())
        elif choice < 0.5:
            yield Amended(state=state(), overlay=True)
        elif choice < 0.65:
            yield Amended(state=state(), overlay=False)
        else:
            yield Removed(paths=tuple(path() for _ in range(rng.randrange(1, 3))))


@pytest.mark.parametrize("seed", range(100))
def test_rows_left_by_each_store_fold_as_all_of_them(seed):
    """Of a timeline whose events are in several stores of a union, with entry times which interleave: folding the
    rows each store leaves (see fold.reduced) gives what folding every row in one order does, and what applying the
    events in that order does"""
    rng = random.Random(seed)
    stores = rng.randrange(1, 4)
    timeline = Timeline("EDeal", "Random", "EDealState")
    times = sorted(on(1) + dt.timedelta(seconds=rng.randrange(1000)) for _ in range(12))
    numbers = [0] * stores
    # Each event as its entry time, its store's place in the union and itself
    written: list[tuple[dt.datetime, int, Event]] = []
    for event, time in zip(_random_events(rng), times, strict=False):
        at = rng.randrange(stores)
        numbers[at] += 1
        written.append(
            (time, at, replace(event, timeline=timeline, number=numbers[at]))
        )
    table = sa.table(
        "events",
        *(
            sa.column(
                name,
                {"number": sa.BigInteger(), "row": sa.Integer()}.get(name, sa.Text()),
            )
            for name in COLUMNS
        ),
    )

    def rows(of: list[tuple[dt.datetime, Event]]) -> pa.Table:
        return pa.Table.from_pylist(
            [
                {**row, "_entry_time": time, "_effective_time": time}
                for time, e in of
                for row in e._rows()
            ],
            _EVENT_SCHEMA,
        )

    def run(query: Any, of: list[tuple[dt.datetime, Event]]) -> list[tuple]:
        sql, params = duckdb_sql(
            query(table, ("EDeal", "EDealState", ["Random"]), fold.Withdrawn())
        )
        with duckdb.connect() as conn:
            conn.register("events", rows(of))
            # Through Arrow, as a store reads them: duckdb's own times need pytz
            found = conn.sql(sql, params=params).to_arrow_table()
        return list(zip(*(column.to_pylist() for column in found.columns), strict=True))

    # In the order applied: a stable sort keeps a store's events with the same entry time in the order written
    in_order = sorted(written, key=lambda w: w[:2])
    # Every row in one store, numbered in that order
    as_one = [
        (time, replace(e, number=i)) for i, (time, _, e) in enumerate(in_order, 1)
    ]
    folded = fold.states([run(fold.fold, as_one)], lambda *_: {}).get("Random", {})
    found = [
        run(fold.reduced, [(time, e) for time, a, e in written if a == at])
        for at in range(stores)
    ]
    merged = fold.states(
        [fold.merged(found, ("EDeal", "EDealState", ["Random"]))], lambda *_: {}
    )
    assert merged.get("Random", {}) == folded == _state(e for *_, e in in_order)


def calendar_state(**keys: Any) -> Any:
    """A version of ECalendarState, as the code of a later or earlier writer might have it"""
    return TypedDict("ECalendarState", keys, total=False)  # pyright: ignore[reportArgumentType]


def test_a_state_may_add_keys(store):
    XLON.timeline(store).create({"name": "XLON"})
    keys = {**ECalendarState.__annotations__, "city": str}
    added = StoredTimeline(XLON, calendar_state(**keys), store)
    added.amend({"city": "London"})
    assert added.state() == {"name": "XLON", "city": "London"}

    # Its schema is recorded beside the first, and once only
    added.amend({"city": "City of London"})
    recorded = store._events(
        lambda table: fold.schemas(table, "ECalendar", "ECalendarState"), "ECalendar"
    )
    assert len(recorded) == 2

    # A writer of the earlier version may still write, and reading ignores the keys it lacks
    XLON.timeline(store).amend({"name": "London"})
    with pytest.warns(UserWarning, match="Ignoring city, which ECalendarState lacks"):
        assert XLON.timeline(store).state() == {"name": "London"}


# ECalendarState, with a key of a type which Arrow has none for
BASE = {**ECalendarState.__annotations__, "code": int | str}


@pytest.mark.parametrize(
    "keys, problem",
    [
        ({"name": str}, "holidays has been removed"),
        (
            {**BASE, "holidays": dict[dt.date, int]},
            "holidays.value is int64, but string",
        ),
        ({**BASE, "city": Required[str]}, "city is new, so it must be NotRequired"),
        # Recorded by the name of its type
        ({**BASE, "code": int | float}, r"code is .*int \| float.*, but .*int \| str"),
    ],
)
def test_a_state_may_not_lose_keys_or_change_their_types(union, store, keys, problem):
    # Against the schema recorded in any store of a union, by any timeline of the state: here of another calendar
    StoredTimeline(XLON, calendar_state(**BASE), store).create({"name": "XLON"})
    paris = StoredTimeline(ECalendar(name="XPAR"), calendar_state(**keys), union)
    with pytest.raises(IncompatibleSchemaError, match=problem):
        paris.create({"name": "XPAR"} | ({"city": "Paris"} if "city" in keys else {}))


# --- Views


@dataclass(frozen=True, kw_only=True)
class VBook(Identifiable):
    name: IdField[str]


@dataclass(frozen=True, kw_only=True)
class VSwap(Unique):
    rate: float


@dataclass(frozen=True, kw_only=True)
class VOption(Unique):
    strike: float


@dataclass(frozen=True, kw_only=True)
class VLeg(Unique):
    book_to: Reference[VBook]
    instrument: Reference[DiscriminatedUnion[VSwap, VOption]]
    quantity: float = 1.0


class VDealState(TypedDict, total=False):
    legs: dict[str, VLeg]
    note: str


class VDeal(Timelined[VDealState, ECalendarState]):
    positions = View(VLeg.c.quantity, by=(VLeg.c.instrument,))
    positions_by_book = View(VLeg.c.quantity, by=(VLeg.c.book_to, VLeg.c.instrument))


@dataclass(frozen=True, kw_only=True)
class VDoubled(Event):
    """Doubles every leg: a step of its own, so worked out in Python"""

    def apply(self, state: Json) -> Json:
        legs = state.get("legs", {})
        return {
            **state,
            "legs": {k: {**v, "quantity": v["quantity"] * 2} for k, v in legs.items()},
        }


for _typ in (VBook, VSwap, VOption, VLeg, VDeal, VDoubled):
    registry.register(_typ.__name__, _typ)

BOOKS = VBook(name="B1"), VBook(name="B2")
INSTRUMENTS = VSwap(rate=0.04), VOption(strike=100.0)


def _positions(
    deals: list[VDeal], store: PersistableStoreBase | UnionStore, time: dt.datetime
) -> dict:
    """positions_by_book, from the state of each deal"""
    sums: dict = {}
    for deal in deals:
        timeline = deal.timeline(store)
        if timeline.cancelled(effective_time=time):
            continue
        for leg in timeline.state(effective_time=time).get("legs", {}).values():
            held = sums.setdefault(leg.book_to, {})
            held[leg.instrument] = held.get(leg.instrument, 0) + leg.quantity
    return sums


@pytest.mark.parametrize("seed", range(4))
def test_a_view_sums_as_the_states_do(union, store, seed):
    rng = random.Random(seed)
    deals = [VDeal(f"D{i}") for i in range(3)]

    def leg() -> VLeg:
        return VLeg(
            book_to=rng.choice(BOOKS),
            instrument=rng.choice(INSTRUMENTS),
            quantity=rng.randrange(1, 10),
        )

    for step in range(30):
        timeline = rng.choice(deals).timeline(rng.choice([union, store]))
        effective_time = on(1) + dt.timedelta(hours=step)
        legs = timeline.state().get("legs", {})
        choice = rng.random()
        try:
            if choice < 0.15 or not timeline.events():
                timeline.create(
                    VDealState(legs={str(k): leg() for k in range(rng.randrange(3))}),
                    restate=True,
                    effective_time=effective_time,
                )
            elif choice < 0.5:
                timeline.amend(
                    VDealState(legs={str(rng.randrange(4)): leg()}),
                    effective_time=effective_time,
                )
            elif choice < 0.6 and legs:
                timeline.remove(
                    ("legs", rng.choice(list(legs))), effective_time=effective_time
                )
            elif choice < 0.7:
                timeline.add(VDoubled(), effective_time=effective_time)
            elif choice < 0.8:
                timeline.cancel(effective_time=effective_time)
            else:
                timeline.delete(
                    rng.choice(timeline.events()), effective_time=effective_time
                )
        except ValueError:
            pass  # e.g. cancelled, or deleting what has been deleted

    for read in (union, store):
        for time in (on(1, 10), on(2), dt.datetime.max):
            expected = _positions(deals, read, time)
            assert VDeal.positions_by_book(read, effective_time=time) == expected
            for book in BOOKS:
                assert VDeal.positions(
                    read, where=VLeg.c.book_to == book, effective_time=time
                ) == expected.get(book, {})
        # Of one deal, by instrument
        for deal in deals:
            by_instrument: dict = {}
            for held in _positions([deal], read, dt.datetime.max).values():
                for instrument, quantity in held.items():
                    by_instrument[instrument] = (
                        by_instrument.get(instrument, 0) + quantity
                    )
            assert deal.positions(read) == by_instrument


def test_a_view_is_of_one_value_of_a_record():
    with pytest.raises(TypeError, match="fields of one class"):
        View(VLeg.c.quantity, by=(EHolder.c.key,))
    with pytest.raises(TypeError, match="is not a field of a class"):
        View("quantity", by=())
    # Not a field of a referenced object, which a state holds as its id
    with pytest.raises(TypeError, match="book_to.name cannot be grouped by"):
        View(VLeg.c.quantity, by=(VLeg.c.book_to.name,))
    with pytest.raises(TypeError, match="book_to cannot be summed: it is not a number"):
        View(VLeg.c.book_to, by=(VLeg.c.instrument,))
    with pytest.raises(TypeError, match="have 0 dicts of VLeg"):

        class _NoLegs(Timelined[ECalendarState]):
            positions = View(VLeg.c.quantity, by=(VLeg.c.instrument,))

    with pytest.raises(TypeError, match="it have 0 dicts of VLeg"):

        class _OtherState(Timelined[VDealState, ECalendarState]):
            positions = View(
                VLeg.c.quantity, by=(VLeg.c.instrument,), state=ECalendarState
            )

    with pytest.raises(TypeError, match="compares a field of VLeg with a value"):
        VDeal.positions(FSStore("memory://views"), where=VLeg.c.quantity > 1)
