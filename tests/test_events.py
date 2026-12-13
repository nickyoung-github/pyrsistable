"""Event-sourced objects, in a single store and in a union of stores. Run against each kind of store that supports
queries."""

import datetime as dt
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any, TypedDict, assert_type, cast
from uuid import uuid4

import pytest
import sqlalchemy as sa
from conftest import POSTGRES_URL
from models import registry
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.schema import CreateSchema, DropSchema

from pyrsistable import (
    FSStore,
    IdField,
    PersistableStoreBase,
    UnionStore,
    WriteConflictError,
)
from pyrsistable.delta_store import DeltaStore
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
    _state,
)
from pyrsistable.fs_store import RecordFormat
from pyrsistable.sql_store import SQLStore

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


@dataclass(frozen=True)
class ECalendar(Timelined[ECalendarState]):
    name: IdField[str]


@dataclass(frozen=True)
class EDeal(Timelined[EDealState, EPositionState, ENamed]):
    deal_id: IdField[str]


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


@dataclass(frozen=True)
class EOddlyNamed(Timelined[ENamed]):
    name: IdField[str]


registry.register("E oddly=named 100%", EOddlyNamed)

XLON = ECalendar(name="XLON")
DEAL = EDeal(deal_id="GE-10Y")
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

    @dataclass(frozen=True)
    class Bare(Timelined):
        name: IdField[str]

    with pytest.raises(TypeError, match="Bare is not declared with its states"):
        Bare(name="a").timeline(store)

    @dataclass(frozen=True)
    class OfDict(Timelined[dict[str, int]]):
        name: IdField[str]

    with pytest.raises(TypeError, match="The states of OfDict are not TypedDicts"):
        OfDict(name="a").timeline(store)

    # It is an Identifiable, so needs id fields
    with pytest.raises(TypeError, match="does not define any id fields"):

        class NoIds(Timelined[ECalendarState]): ...


def test_a_new_subject_is_written_with_its_first_event(store, monkeypatch):
    """In one write: so that neither is persisted without the other"""
    written = []
    write = store.write

    def counted(objects, *args, **kwargs):
        written.append({type(o).__name__ for o in objects})
        write(objects, *args, **kwargs)

    monkeypatch.setattr(store, "write", counted)
    timeline = DEAL.timeline(store)
    timeline.create({"terms": {"price": 98.5}})
    timeline.amend({"terms": {"price": 99.0}})
    assert written == [{"EDeal", "Created"}, {"Amended"}]
    assert store.read([DEAL.object_id]) and timeline.state() == {"terms": {"price": 99.0}}  # fmt: skip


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
    assert not store.read([DEAL.object_id])

    created = timeline.create(
        {"terms": {"price": 98.5, "quantity": 10e6}, "references": {"ISIN": "US1"}}
    )
    assert isinstance(created, Created) and created.number == 1
    assert created.timeline == Timeline(str(DEAL.object_id), "EDealState")
    assert created.timeline.last == str(created.object_id)
    # The event holds the state it gave, in JSON form
    assert created.state == {
        "terms": {"price": 98.5, "quantity": 10e6},
        "references": {"ISIN": "US1"},
    }
    assert timeline.events() == timeline.active() == [created]
    # Creating the timeline also writes the subject
    assert EDeal.read(store, deal_id="GE-10Y") == DEAL
    with pytest.raises(ValueError, match="has already been created"):
        timeline.create({})

    # Amending changes only the keys given, merging nested dicts
    amended = timeline.amend({"terms": {"price": 98.6}, "references": {"CUSIP": "1"}})
    assert isinstance(amended, Amended) and amended.number == 2
    assert amended.timeline.last == str(amended.object_id)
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
    # The subject is written with the first event, so it takes effect when that does
    assert EDeal.read(store, deal_id=DEAL.deal_id, effective_time=on(1)) == DEAL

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
    assert EDeal(deal_id="Other").timeline(store).events() == []


def test_what_is_left_is_a_state(store):
    timeline = DEAL.timeline[ENamed](store)
    created = timeline.create({"name": "GE 10 year"})
    # Both of these would leave the state without its required key
    with pytest.raises(ValidationError):
        timeline.remove(("name",))
    with pytest.raises(ValidationError):
        timeline.delete(created)
    assert timeline.events() == [created]


def test_a_writer_who_has_not_read_the_latest_is_refused(store):
    timeline = DEAL.timeline(store)
    created = timeline.create({"terms": {"price": 98.5}})
    read = created.timeline
    amended = timeline.amend({"terms": {"price": 98.6}})

    # Simulate a second writer who read the timeline before the amendment was written
    late = replace(read, last="theirs")
    written = read.object_entry_time
    assert written
    late._set_object_entry_time(written)
    with pytest.raises(WriteConflictError, match="since the version written at"):
        store.write([Cancelled(timeline=late, number=2)])
    # ...and one who read it before it was created at all
    first = replace(read, last="theirs")
    first._set_object_entry_time(dt.datetime.min.replace(tzinfo=UTC))
    with pytest.raises(WriteConflictError, match="since the version written at"):
        store.write([Cancelled(timeline=first, number=1)])
    assert timeline.events() == [created, amended]


def test_ours_stand_over_theirs(theirs, ours, union):
    assert ours.state() == theirs.state() == {"holidays": {BOXING: "Boxing Day"}}
    # Our store has no events yet, and reading does not copy the calendar into it
    assert numbered(ours) == [(1, Created)]
    assert not union.layers[0].read([XLON.object_id])

    expected = ours.amend({"holidays": {FUNERAL: "State funeral (expected)"}})
    assert expected.number == 2
    assert ours.state()["holidays"][FUNERAL] == "State funeral (expected)"
    assert FUNERAL not in theirs.state()["holidays"]

    # The back store writes without knowing about our event. Ours still wins, however many times they write
    official = theirs.amend({"holidays": {FUNERAL: "Bank Holiday", EASTER: "Easter"}})
    theirs.amend({"holidays": {FUNERAL: "Bank Holiday for the State Funeral"}})
    assert official.number == expected.number
    assert ours.state()["holidays"] == {
        BOXING: "Boxing Day",
        FUNERAL: "State funeral (expected)",
        EASTER: "Easter",
    }
    assert [e.number for e in ours.events()] == [1, 2, 3, 2]
    assert ours.active()[-1] == expected

    # Once we delete ours, theirs takes effect
    assert ours.delete(expected).number == 4
    assert ours.state()["holidays"][FUNERAL] == "Bank Holiday for the State Funeral"

    # We can delete one of their events. It has the same number as one of ours, and the right one is deleted
    ours.delete(official)
    assert ours.state()["holidays"] == {
        BOXING: "Boxing Day",
        FUNERAL: "Bank Holiday for the State Funeral",
    }
    assert theirs.state()["holidays"][EASTER] == "Easter"

    # We remove a value of theirs, and it stays removed even when they restate their whole state
    ours.remove(("holidays", BOXING))
    theirs.create(
        {"holidays": {BOXING: "Boxing Day", EASTER: "Easter Monday"}}, restate=True
    )
    assert ours.state() == {"holidays": {EASTER: "Easter Monday"}}
    # They cancel the timeline, and we can delete their cancellation
    cancel = theirs.cancel()
    assert ours.cancelled()
    ours.delete(cancel)
    assert theirs.cancelled() and not ours.cancelled()


def test_provisional_gives_way(theirs, ours):
    expected = ours.amend({"holidays": {FUNERAL: "Expected"}}, provisional=True)
    assert expected.provisional
    gone = ours.remove(("holidays", BOXING), provisional=True)
    named = ours.amend({"name": "Ours"}, overlay=False, provisional=True)
    assert ours.state() == {"holidays": {FUNERAL: "Expected"}, "name": "Ours"}

    # Our provisional events do not give way to an event of theirs that touches different values
    theirs.amend({"holidays": {EASTER: "Easter"}})
    assert ours.active()[-3:] == [expected, gone, named]

    # Each one gives way when they write an event touching the same value, or a value containing it
    theirs.amend({"holidays": {FUNERAL: "Bank Holiday"}})
    assert ours.active()[-2:] == [gone, named]
    assert ours.state()["holidays"] == {FUNERAL: "Bank Holiday", EASTER: "Easter"}
    theirs.amend({"name": "London"}, overlay=False)
    assert ours.active()[-1] == gone and ours.state()["name"] == "London"
    theirs.create({"holidays": {BOXING: "Boxing Day"}}, restate=True)
    assert ours.active() == theirs.active()
    assert ours.state() == {"holidays": {BOXING: "Boxing Day"}}

    # A provisional event written after seeing all of theirs stands until they write again
    again = ours.create({"holidays": {}, "note": None}, restate=True, provisional=True)
    assert ours.state() == {"holidays": {}}
    theirs.remove(("holidays", BOXING))
    assert again not in ours.active()


def test_provisional_gives_way_whatever_its_number(theirs, ours):
    # Our event numbers are ahead of theirs here, so numbers cannot tell us what our writer had seen: `seen` does
    for name in "abc":
        ours.amend({"name": name})
    expected = ours.amend({"holidays": {FUNERAL: "Expected"}}, provisional=True)
    assert expected.seen == (str(theirs.events()[-1].object_id),)
    official = theirs.amend({"holidays": {FUNERAL: "Bank Holiday"}})
    assert official.number < expected.number
    assert expected not in ours.active()
    assert ours.state() == {
        "holidays": {BOXING: "Boxing Day", FUNERAL: "Bank Holiday"},
        "name": "c",
    }
    # A cancellation of theirs touches no values, so our provisional event does not give way to it
    kept = ours.amend({"name": "d"}, provisional=True)
    theirs.cancel()
    assert kept in ours.active() and ours.cancelled()


def test_provisional_as_of_a_time_before_the_last_event_it_saw(theirs, ours):
    start = dt.datetime.now(UTC)

    def day(days: int) -> dt.datetime:
        return start + dt.timedelta(days=days)

    # Our provisional event is written having seen all of theirs, and takes effect before the last of them
    named = theirs.amend({"name": "London"}, effective_time=day(1))
    theirs.amend({"holidays": {EASTER: "Easter"}}, effective_time=day(5))
    expected = ours.amend({"name": "Ours"}, provisional=True, effective_time=day(2))
    # As of day 3 the last event our writer saw is not yet in effect. Ours still stands over those it had seen
    assert ours.active(day(3))[-2:] == [named, expected]
    # ...and gives way to one it had not seen, once that is in effect
    theirs.amend({"name": "XLON"}, effective_time=day(3))
    assert expected in ours.active(day(2)) and expected not in ours.active(day(3))


def test_of_unions_of_unions(layer, theirs, union):
    nearest = UnionStore(layer("nearest"), union)
    middle, front = XLON.timeline(union), XLON.timeline(nearest)
    middle.amend({"name": "Middle"})
    front.amend({"name": "Front"})
    theirs.amend({"name": "Back"})
    assert [e.number for e in front.events()] == [1, 2, 2, 3]
    assert (theirs.state().get("name"), middle.state().get("name")) == (
        "Back",
        "Middle",
    )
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

    assert store._events(stored, "EDeal") == [
        (1, 0, "EventCreated", "event", None, None, None, None),
        (1, 1, "EventCreated", "remove", "", None, None, None),
        (1, 2, "EventCreated", "set", "terms/price/", None, "98.5", None),
        # A step of a path is followed by /, and one within it is written ~1
        (1, 3, "EventCreated", "set", "references/a~1b/", None, '"1"', None),
        (2, 0, "EventAmended", "event", None, None, None, None),
        (2, 1, "EventAmended", "set", "terms/quantity/", None, "10000000.0", None),
        (3, 0, "EventRemoved", "event", None, None, None, None),
        # With the dict which held what it removes, by which the store knows that the dict is still there
        (3, 1, "EventRemoved", "remove", "references/a~1b/", "references/", None, None),
        (4, 0, "EventDeleted", "withdraw", None, None, None, str(removed.object_id)),
    ]
    assert timeline.state() == created.state | {"terms": {"price": 98.5, "quantity": 10e6}}  # fmt: skip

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
    """Its events are not read, unless one of them is provisional or has a step of its own"""
    ours.amend({"holidays": {FUNERAL: "State funeral"}, "name": "Ours"})
    theirs.amend({"holidays": {EASTER: "Easter"}, "name": "Theirs"})
    ours.remove(("holidays", BOXING))
    expected = {
        "holidays": {FUNERAL: "State funeral", EASTER: "Easter"},
        "name": "Ours",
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

    ours.amend({"note": "For now"}, provisional=True)
    read.clear()
    assert ours.state() == expected | {"note": "For now"}
    assert read


def test_events_of_our_own(store):
    timeline = DEAL.timeline(store)
    with pytest.raises(ValueError, match="has not been created"):
        timeline.add(EUpsized, by=0.1)
    timeline.create({"terms": {"price": 100.0, "quantity": 1000.0}})
    upsized = timeline.add(EUpsized, by=0.5)
    assert isinstance(upsized, EUpsized) and upsized.number == 2
    assert timeline.state() == {"terms": {"price": 100.0, "quantity": 1500.0}}

    # The values set by the events between those with steps of their own are worked out by the store
    timeline.amend({"terms": {"price": 101.0}, "references": {"ISIN": "US1"}})
    noted = timeline.add(ENoted, note="Checked")
    valued = timeline.add(EValued, state={"terms": {"price": 102.0}})
    again = timeline.add(EUpsized, by=1.0)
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
        timeline.add(EValued, state={"terms": {"prce": 1.0}})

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
    theirs.add(EUpsized, by=1.0)
    ours.amend({"terms": {"price": 50.0}})
    ours.add(EValued, state={"references": {"ISIN": "US1"}})
    # Theirs are applied before ours, though this one is written after
    upsized = theirs.add(EUpsized, by=0.5)
    assert ours.state() == {
        "terms": {"price": 50.0, "quantity": 3000.0},
        "references": {"ISIN": "US1", "worth": "150000"},
    }
    ours.delete(upsized)
    assert ours.state().get("references") == {"ISIN": "US1", "worth": "100000"}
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
    one, other = DEAL.timeline(store), EDeal(deal_id="Other").timeline(store)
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
            for row in store._events(lambda table: sa.select(table.c.timeline), "EDeal")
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
        deal = EDeal(deal_id=f"Random {d}")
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
            ours = EDeal(deal_id=f"Random {d}").timeline(union)
            known = ours._read()
            expected = _state(_active(_as_of(known, dt.datetime.max, at), known))
            assert ours.state(entry_time=at) == expected
