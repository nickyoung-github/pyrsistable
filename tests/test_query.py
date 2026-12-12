"""Queries, of every store supporting them: see conftest.STORE_KINDS"""
# To type checkers, a class's field is of its type, so one which may be None has no fields
# pyright: reportOptionalMemberAccess=false

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from ipaddress import IPv4Address
from typing import Annotated, Any, cast

import pytest
import sqlalchemy as sa
from conftest import PARQUET
from models import registry
from pydantic import BaseModel, ConfigDict, Field
from pydantic.dataclasses import dataclass as pydantic_dataclass

from pyrsistable import (
    DiscriminatedUnion,
    Identifiable,
    IdField,
    PersistableStoreBase,
    Reference,
    UnsupportedTypeError,
    query,
    sql_store,
)
from pyrsistable.query import FieldColumn, col, columns, select


class Sector(StrEnum):
    BANK = "bank"
    FUND = "fund"


@dataclass(frozen=True, kw_only=True)
class QAddress:
    city: str
    country: str
    floor: int | None = None
    opened: dt.date | None = None


@dataclass(frozen=True, kw_only=True)
class QParty(Identifiable):
    name: IdField[str]
    country: str
    rating: int = 3
    sector: Sector = Sector.BANK
    limit: Decimal = Decimal(0)
    score: Annotated[int, Field(ge=0)] = 0
    since: dt.datetime | None = None
    address: QAddress | None = None
    parent: "Reference[QParty] | None" = None


@dataclass(frozen=True, kw_only=True)
class QBroker(Identifiable):
    name: IdField[str]


@dataclass(frozen=True, kw_only=True)
class QTrade(Identifiable):
    trade_id: IdField[str]
    party: Reference[QParty]
    notional: float
    broker: Reference[QBroker] | None = None


class QModel(Identifiable, BaseModel):
    key: IdField[str]
    value: int = 5
    party: Reference[QParty] | None = None
    either: Reference[QParty | QBroker] | None = None


@dataclass(kw_only=True, slots=True)
class QSlots(Identifiable):
    key: IdField[str]
    value: int = 5


@pydantic_dataclass(kw_only=True, config=ConfigDict(validate_assignment=True))
class QValidating(Identifiable):
    """Validated by pydantic when it is made, and its fields set"""

    key: IdField[str]
    value: int = 5


@dataclass(frozen=True, kw_only=True)
class QUnregistered(Identifiable):
    key: IdField[str]
    value: int = 5


@dataclass(frozen=True, kw_only=True)
class QDog:
    name: str
    bark: str = "woof"
    size: int = 1


@dataclass(frozen=True, kw_only=True)
class QCat:
    name: str
    lives: int = 9
    size: str = "small"


@dataclass(frozen=True, kw_only=True)
class QKennel(Identifiable):
    key: IdField[str]
    pet: DiscriminatedUnion[QDog, QCat, int] | None = None
    owner: Reference[QParty | QBroker] | None = None
    tags: tuple[str, ...] = ()
    pair: tuple[int, str] | None = None
    by_name: dict[str, int] | None = None
    breeds: frozenset[str] = frozenset()


@dataclass(frozen=True, kw_only=True)
class QMixed(Identifiable):
    """Fields with no Arrow type, which a store holds as JSON if it can hold them"""

    key: IdField[str]
    either: int | str | None = None
    address: IPv4Address | None = None
    mixed: frozenset[int | str] | None = None


@dataclass(frozen=True)
class QTimed:
    city: str = "Ghent"
    lasts: dt.timedelta = dt.timedelta(0)


@dataclass(frozen=True, kw_only=True)
class QJson(Identifiable):
    """Fields which JSON holds as something duckdb does not read as their type"""

    key: IdField[str]
    lasts: dt.timedelta = dt.timedelta(minutes=5)
    raw: bytes = b""
    nested: tuple[tuple[int, ...], ...] = ()
    address: QTimed = QTimed()


@dataclass(frozen=True, kw_only=True)
class QRanked(Identifiable):
    key: IdField[str]
    rank: int = 0


@dataclass(frozen=True, kw_only=True)
class QGraded(Identifiable):
    key: IdField[str]
    rank: str = "a"


for _typ in (
    QRanked,
    QGraded,
    QParty,
    QBroker,
    QTrade,
    QModel,
    QSlots,
    QValidating,
    QKennel,
    QJson,
    QMixed,
):
    registry.register(_typ.__name__, _typ)

# Stand-ins for the classes, whose attributes are the query columns of their fields
party, trade, model, kennel = (
    columns(QParty),
    columns(QTrade),
    columns(QModel),
    columns(QKennel),
)

T0 = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
BE = QParty(
    name="Belgo",
    country="Belgium",
    limit=Decimal("2.5"),
    since=T0,
    address=QAddress(
        city="Ghent", country="Belgium", floor=2, opened=dt.date(2020, 1, 1)
    ),
)
US = QParty(name="USCo", country="USA", rating=5, sector=Sector.FUND, parent=BE)
UK = QParty(name="UKCo", country="UK", parent=US, address=QAddress(city="Leeds", country="UK"))  # fmt: skip
T1, T2, T3 = (
    QTrade(trade_id="T1", party=US, notional=10.0),  # Its party's parent is Belgian
    QTrade(trade_id="T2", party=UK, notional=20.0),  # Its party's parent's parent is
    QTrade(trade_id="T3", party=BE, notional=30.0),  # Its party has no parent
)


@pytest.fixture
def db(store, store_kind):
    store.write([T1, T2, T3])
    return store


def names(objects) -> set[str]:
    return {getattr(o, "name", None) or o.trade_id for o in objects}


def test_all(db):
    assert names(db.exec(select(QParty))) == {"Belgo", "USCo", "UKCo"}


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        (lambda: party.country == "USA", {"USCo"}),
        (lambda: party.country != "USA", {"Belgo", "UKCo"}),
        (lambda: col(party.country).in_(["USA", "UK"]), {"USCo", "UKCo"}),
        (lambda: col(party.country).in_([]), set()),
        (lambda: col(party.country).startswith("U"), {"USCo", "UKCo"}),
        (lambda: party.rating > 3, {"USCo"}),
        (lambda: col(party.rating).between(1, 3), {"Belgo", "UKCo"}),
        (lambda: party.name == "Belgo", {"Belgo"}),  # An id field
        (lambda: party.sector == Sector.FUND, {"USCo"}),
        (lambda: party.limit == Decimal("2.5"), {"Belgo"}),
        # At the same instant, in another time zone
        (
            lambda: (
                party.since
                == T0.astimezone(dt.timezone(dt.timedelta(hours=5)))
            ),
            {"Belgo"},
        ),
        (lambda: col(party.since).is_(None), {"USCo", "UKCo"}),
        (lambda: (party.country == "USA") | (party.rating == 3), {"Belgo", "USCo", "UKCo"}),
        (lambda: sa.or_(col(party.country == "UK"), col(party.rating > 3)), {"USCo", "UKCo"}),
        (lambda: ~col(party.country == "UK"), {"Belgo", "USCo"}),
        # Of an embedded object
        (lambda: party.address.country == "Belgium", {"Belgo"}),
        (lambda: party.address.floor == 2, {"Belgo"}),
        (lambda: col(party.address.floor).is_(None), {"USCo", "UKCo"}),
        (lambda: col(party.address).is_(None), {"USCo"}),
        (lambda: col(party.address).is_not(None), {"Belgo", "UKCo"}),
        # A reference
        (lambda: party.parent == BE, {"USCo"}),
        (lambda: party.parent == BE.object_id, {"USCo"}),
        (lambda: party.parent != BE, {"UKCo"}),  # Not Belgo, which has none
        (lambda: col(party.parent).in_([BE, US]), {"USCo", "UKCo"}),
        (lambda: col(party.parent).in_([BE, None]), {"USCo"}),
        (lambda: col(party.parent).is_(None), {"Belgo"}),
        # Of a referenced object
        (lambda: party.parent.country == "Belgium", {"USCo"}),
        (lambda: party.parent.parent.country == "Belgium", {"UKCo"}),
        (lambda: party.parent.address.city == "Ghent", {"USCo"}),
        (lambda: col(party.parent.rating).is_(None), {"Belgo"}),
    ],
)  # fmt: skip
def test_where(db, condition, expected):
    assert names(db.exec(select(QParty).where(condition()))) == expected


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        (lambda: trade.party.country == "USA", {"T1"}),
        (lambda: trade.party.parent.country == "Belgium", {"T1"}),
        (lambda: trade.party.parent.parent.country == "Belgium", {"T2"}),
        (lambda: (trade.party.parent.country == "Belgium") | (trade.notional > 25), {"T1", "T3"}),
        (lambda: trade.party.parent == BE, {"T1"}),
        # Following a reference once
        (lambda: sa.and_(col(trade.party.country == "USA"), col(trade.party.rating == 5)), {"T1"}),
        # None of its type are persisted
        (lambda: trade.broker.name == "Brokers", set()),
        (lambda: col(trade.broker.name).is_(None), {"T1", "T2", "T3"}),
    ],
)  # fmt: skip
def test_where_through_references(db, condition, expected):
    assert names(db.exec(select(QTrade).where(condition()))) == expected


def test_conditions_are_all_met(db):
    query = select(QParty).where(party.rating == 3).where(party.country == "UK")
    assert names(db.exec(query)) == {"UKCo"}
    assert names(db.exec(select(QParty).where(party.rating == 3, party.country == "UK"))) == {"UKCo"}  # fmt: skip


def test_objects_are_as_read(db):
    (found,) = db.exec(select(QTrade).where(trade.trade_id == "T2"))
    assert found == T2
    assert found.party.parent.parent == BE
    assert found.object_entry_time is not None


def test_nothing_persisted(store):
    assert store.exec(select(QParty).where(party.country == "USA")) == []


def test_what_is_persisted_is_asked_only_if_a_query_is_refused(
    db, store_kind, monkeypatch
):
    """Of files, a query is one statement, unless it is of a type none of which is persisted, or a field in no file"""
    if store_kind not in ("Parquet", "Json"):
        pytest.skip("Of files which duckdb finds for itself")
    statements = []
    duckdb_sql = query.duckdb_sql

    def counted(statement):
        statements.append(statement)
        return duckdb_sql(statement)

    monkeypatch.setattr(query, "duckdb_sql", counted)
    # Of trades and, by reference, parties
    assert names(db.exec(select(QTrade).where(trade.party.country == "USA"))) == {"T1"}
    assert len(statements) == 1

    # No broker is persisted
    statements.clear()
    assert db.exec(select(QTrade).where(trade.broker.name == "B")) == []
    assert len(statements) > 1


def test_latest_versions(db):
    moved = QParty(name="USCo", country="Canada", rating=5, parent=BE)
    moved.write(db)
    # Not as it was
    assert db.exec(select(QParty).where(party.country == "USA")) == []
    assert db.exec(select(QParty).where(party.country == "Canada")) == [moved]
    # Nor as the object referenced was
    assert db.exec(select(QTrade).where(trade.party.country == "USA")) == []
    assert names(db.exec(select(QTrade).where(trade.party.country == "Canada"))) == {"T1"}  # fmt: skip


def test_as_of(db):
    before = dt.datetime.now(dt.UTC)
    QParty(name="USCo", country="Canada", parent=BE).write(db)
    usa = select(QParty).where(party.country == "USA")
    assert db.exec(usa, entry_time=before) == [US]
    assert db.exec(usa, effective_time=before) == [US]
    trades = select(QTrade).where(trade.party.country == "USA")
    assert db.exec(trades, entry_time=before) == [T1]
    assert db.exec(select(QParty), entry_time=T0) == []


def test_sql_store_looks_up_latest_versions(db, store_kind, monkeypatch):
    """An SQLStore finds each object's latest version by its key. Ranking every record of a table instead, as the
    stores of files do, takes as long as the table is big, however few objects the query selects"""
    if store_kind not in ("SQLite", "PostgreSQL"):
        pytest.skip("Of an SQLStore")
    built = []
    build = sql_store.build

    def kept(*args):
        built.append(str(made := build(*args)))
        return made

    monkeypatch.setattr(sql_store, "build", kept)
    before = dt.datetime.now(dt.UTC)
    QParty(name="USCo", country="Canada", parent=BE).write(db)
    trades = select(QTrade).where(trade.party.country == "USA")
    assert db.exec(trades) == []
    assert db.exec(trades, entry_time=before) == [T1]
    assert db.exec(trades, effective_time=before) == [T1]

    now, *earlier = built
    assert "_latest_versions" in now
    assert all(
        "NOT (EXISTS" in sql and "_latest_versions" not in sql for sql in earlier
    )
    assert "row_number" not in "".join(built)


def test_deleted(db):
    UK.del_(db)
    assert names(db.exec(select(QParty))) == {"Belgo", "USCo"}
    # Though referenced objects may be, as read resolves them
    assert db.exec(select(QTrade).where(trade.party.country == "UK")) == [T2]


def test_field_added_since_written(db, redefine):
    @dataclass(frozen=True, kw_only=True)
    class Grown(Identifiable):
        name: IdField[str]
        country: str
        region: str = "EMEA"
        address: QAddress | None = None

    redefine(QParty, Grown)
    grown = columns(Grown)
    # Not persisted, so null, though read as its default
    assert db.exec(select(Grown).where(grown.region == "EMEA")) == []
    assert len(db.exec(select(Grown).where(col(grown.region).is_(None)))) == 3


def test_models_slots_and_validating_dataclasses(db):
    objects = [
        QModel(key="a", value=1, party=US, either=US),
        QModel(key="b"),
        QSlots(key="a", value=1),
        QSlots(key="b"),
        QValidating(key="a", value=1),
        QValidating(key="b"),
    ]
    db.write(objects)
    for typ in (QModel, QSlots, QValidating):
        # By a function, which is given the stand-in
        (found,) = db.exec(select(typ).where(lambda its: its.value > 3))
        assert (found.key, found.value) == ("b", 5)
    assert [m.key for m in db.exec(select(QModel).where(model.party.country == "USA"))] == ["a"]  # fmt: skip


def test_stand_in_as_an_attribute_of_the_class(db):
    assert names(db.exec(select(QParty).where(QParty.c.country == "USA"))) == {"USCo"}
    assert names(db.exec(select(QTrade).where(QTrade.c.party.parent == BE))) == {"T1"}
    # Of a model too, and of a class with slots
    db.write([QModel(key="a", party=US), QSlots(key="s", value=1)])
    assert [m.key for m in db.exec(select(QModel).where(QModel.c.party.country == "USA"))] == ["a"]  # fmt: skip
    assert [s.key for s in db.exec(select(QSlots).where(QSlots.c.value == 1))] == ["s"]

    # A field named c is not given it as its default: and is the field, of an object
    @dataclass(frozen=True, kw_only=True)
    class Named(Identifiable):
        key: IdField[str]
        c: int

    class NamedModel(Identifiable, BaseModel):
        key: IdField[str]
        c: int

    for typ in (Named, NamedModel):
        with pytest.raises((TypeError, ValueError), match="c"):
            typ(key="k")  # pyright: ignore[reportCallIssue]
        assert typ(key="k", c=5).c == 5
    # To type checkers, c is then the field
    assert isinstance(cast(Any, Named.c).key, FieldColumn)

    @dataclass(frozen=True, kw_only=True)
    class Defaulted(Identifiable):
        key: IdField[str]
        c: int = 5

    # With a default, the class's attribute is that: its stand-in is from columns
    assert Defaulted.c == 5 and isinstance(columns(Defaulted).c, FieldColumn)


def test_classes_are_as_they_were():
    # A class's own attribute for a field is its default, if it has one: not a column
    assert QParty.rating == 3 and not hasattr(QParty, "country")
    assert not hasattr(QModel, "value")
    slots = QSlots(key="c")
    slots.value = 7
    assert slots.value == 7


def test_fields_which_hold_any_of_several_classes(db):
    """A DiscriminatedUnion, and a Reference to a union: with the fields of them all"""
    db.write(
        [
            QKennel(key="dog", pet=QDog(name="Rex"), owner=US),
            QKennel(
                key="cat", pet=QCat(name="Tom", lives=7), owner=QBroker(name="USCo")
            ),
            QKennel(key="number", pet=3, owner=BE),
            QKennel(key="none"),
        ]
    )

    def keys(*conditions) -> set[str]:
        return {k.key for k in db.exec(select(QKennel).where(*conditions))}

    # To type checkers, a field is of the union: which has only the fields each of its classes has
    pet, owner = cast(Any, kennel.pet), cast(Any, kennel.owner)
    # A field which each of the classes has
    assert keys(pet.name == "Rex") == {"dog"}
    assert keys(pet.name.in_(["Rex", "Tom"])) == {"dog", "cat"}
    # And one which only one of them has: null of the others
    assert keys(pet.lives < 9) == {"cat"}
    assert keys(pet.bark == "woof") == {"dog"}
    assert keys(pet.bark.is_(None)) == {"cat", "number", "none"}
    assert keys(pet.is_(None)) == {"none"}
    # Through a Reference, to the class of whichever is referenced
    assert keys(owner.name == "USCo") == {"dog", "cat"}
    assert keys(owner.country == "USA") == {"dog"}
    assert keys(owner.parent.country == "Belgium") == {"dog"}
    assert keys(owner == BE) == {"number"}
    assert keys(lambda k: k.owner.name == "Belgo", lambda k: k.key == "dog") == set()

    # A field of the same name is to be of one type in them all
    with pytest.raises(TypeError, match="pet.size is of another type in each"):
        keys(pet.size == 1)
    # And what holds no object is a column, of no fields
    assert isinstance(kennel.tags, FieldColumn)
    with pytest.raises(TypeError, match="pet is an embedded QDog | QCat"):
        select(QKennel).where(kennel.pet == QDog(name="Rex"))
    with pytest.raises(AttributeError, match="QDog | QCat has no field 'wings'"):
        _ = pet.wings


def test_decimals_compare_as_numbers(db):
    """In SQLite too, which holds them as text: in which 10 is before 9, and 2.50 is not 2.5"""
    limits = {"two": "2.50", "nine": "9.999999999999999999", "ten": "10", "less": "-3"}
    db.write(
        [
            QParty(name=name, country="x", limit=Decimal(limit))
            for name, limit in limits.items()
        ]
    )

    def found(condition) -> set[str]:
        parties = db.exec(select(QParty).where(QParty.c.country == "x", condition))
        return {p.name for p in parties}

    limit = col(QParty.c.limit)
    assert found(limit > Decimal(3)) == {"nine", "ten"}
    assert found(limit < Decimal(9)) == {"two", "less"}
    assert found(limit >= Decimal("10.000000000000000000")) == {"ten"}
    assert found(limit.between(Decimal(-3), Decimal("2.5"))) == {"two", "less"}
    assert found(limit == Decimal("2.5")) == {"two"}
    assert found(limit.in_([Decimal("10.0"), Decimal("-3.00")])) == {"ten", "less"}
    # And with a number which is not a Decimal
    assert found(limit > 9.5) == {"nine", "ten"}
    # And are ordered as numbers
    ordered = select(QParty).where(QParty.c.country == "x").order_by(limit)
    assert [p.name for p in db.exec(ordered)] == ["less", "two", "nine", "ten"]
    both = select(QParty, QBroker).where(lambda b: col(b.name).in_(limits))
    by_limit = both.order_by(lambda b: col(cast(Any, b).limit).desc())
    assert [p.name for p in db.exec(by_limit)] == ["ten", "nine", "two", "less"]


def test_values_are_to_be_of_the_fields_type(db):
    """As pydantic validates one: so that no store finds nothing, or fails as its database does"""
    for condition, message in (
        (
            lambda: QParty.c.rating == "x",
            "Cannot compare 'x' with rating: Input should be a valid integer",
        ),
        (lambda: col(QParty.c.rating).in_([3, "x"]), "Cannot compare 'x' with rating"),
        (lambda: col(QParty.c.since) > "yesterday", "with since"),
        (lambda: QParty.c.sector == "farm", "with sector"),
        (lambda: QTrade.c.party.rating > 2.5, "with party.rating"),
    ):
        with pytest.raises(TypeError, match=message):
            db.exec(select(QTrade if "party" in message else QParty).where(condition()))
    # What pydantic makes one of is one: and it need not meet what constrains the field
    assert names(db.exec(select(QParty).where(QParty.c.rating == "5"))) == {"USCo"}
    assert names(db.exec(select(QParty).where(QParty.c.sector == "fund"))) == {"USCo"}
    assert names(db.exec(select(QParty).where(col(QParty.c.since) >= "2026-01-01T00:00:00Z"))) == {"Belgo"}  # fmt: skip
    assert names(db.exec(select(QParty).where(QParty.c.score > -1))) == {"Belgo", "USCo", "UKCo"}  # fmt: skip


def test_references_compare_with_objects_they_may_refer_to(db):
    """Or their ids: anything else could only find nothing, so is refused as a value of the wrong type is"""
    for value in (US, US.object_id, str(US.object_id)):
        assert names(db.exec(select(QTrade).where(QTrade.c.party == value))) == {"T1"}
    assert names(db.exec(select(QTrade).where(col(QTrade.c.party).in_([US, UK])))) == {"T1", "T2"}  # fmt: skip

    for value, message in (
        (123, "Cannot compare 123 with party: it is neither an object nor"),
        ("USCo", "Cannot compare 'USCo' with party: it is neither an object nor"),
        (T1, "Cannot compare QTrade/.* with party: it refers to QParty"),
        (str(T1.object_id), "with party: it refers to QParty"),
    ):
        with pytest.raises(TypeError, match=message):
            db.exec(select(QTrade).where(QTrade.c.party == value))
    with pytest.raises(TypeError, match="with party.parent: it refers to QParty"):
        db.exec(select(QTrade).where(col(QTrade.c.party.parent).in_([BE, T1])))


def test_collections_compare_whole(db, store_kind):
    """As each store holds them: SQLStore as JSON, in which a tuple of given items is a list"""
    held = QKennel(
        key="a",
        tags=("b", "a"),
        pair=(1, "x"),
        by_name={"b": 1, "a": 2},
        breeds=frozenset({"pug", "collie", "beagle"}),
    )
    db.write([held, QKennel(key="b", tags=("a",), pair=(2, "x"), by_name={"a": 2})])
    for condition in (
        kennel.tags == ("b", "a"),
        kennel.by_name == {"b": 1, "a": 2},
        kennel.breeds == {"beagle", "pug", "collie"},
    ):
        assert db.exec(select(QKennel).where(condition)) == [held]
    if store_kind in (*PARQUET, "Json"):
        # Whatever order its keys were written in
        other_order = kennel.by_name == {"a": 2, "b": 1}
        assert db.exec(select(QKennel).where(other_order)) == [held]
    assert db.exec(select(QKennel).where(kennel.tags == ("a", "b"))) == []

    if store_kind == "Json":
        # In which a tuple of given items is a list too: which duckdb does not read as what Parquet holds
        with pytest.raises(UnsupportedTypeError, match="cannot query pair"):
            db.exec(select(QKennel).where(kennel.pair == (1, "x")))
    else:
        assert db.exec(select(QKennel).where(kennel.pair == (1, "x"))) == [held]
        assert db.exec(select(QKennel).where(kennel.pair == (1, "y"))) == []


def test_what_json_holds_otherwise_cannot_be_compared(store, store_kind):
    """Rather than find nothing: a duration is text in JSON, bytes are base64, and so on"""
    if store_kind != "Json":
        pytest.skip("Of JSON only")
    QJson(key="a").write(store)
    for condition, name in (
        (QJson.c.lasts > dt.timedelta(minutes=1), "lasts"),
        (QJson.c.raw == b"\x00", "raw"),
        (QJson.c.nested == ((1, 2),), "nested"),
        (QJson.c.address.lasts == dt.timedelta(0), "address.lasts"),
    ):
        with pytest.raises(UnsupportedTypeError, match=f"cannot query {name}: it is"):
            store.exec(select(QJson).where(condition))
    # The rest of it can be
    assert store.exec(select(QJson).where(QJson.c.address.city == "Ghent")) == [QJson(key="a")]  # fmt: skip
    assert store.exec(select(QJson).where(QJson.c.key == "b")) == []


MIXED = frozenset({"alpha", "beta", "gamma", "delta", 1, 2, 3})


def test_fields_held_as_json_compare_whole(store, store_kind):
    """Those with no Arrow type, which Parquet cannot hold: a union, or a type Arrow has none for"""
    if store_kind in PARQUET:
        pytest.skip("Cannot hold them")
    address = IPv4Address("10.0.0.1")
    store.write(
        [
            QMixed(key="a", either=5, address=address, mixed=MIXED),
            QMixed(key="b", either="x"),
            QMixed(key="c"),
        ]
    )
    for condition, expected in (
        (QMixed.c.either == 5, "a"),
        (QMixed.c.either == "x", "b"),
        (QMixed.c.either == "5", ""),
        (QMixed.c.either != 5, "b"),
        (col(QMixed.c.either).in_([5, "x"]), "ab"),
        (col(QMixed.c.either).is_(None), "c"),
        (col(QMixed.c.either).is_not(None), "ab"),
        (QMixed.c.address == address, "a"),
        # A set, whatever order its items were written in
        (QMixed.c.mixed == frozenset(sorted(MIXED, key=str)), "a"),
        (QMixed.c.mixed == MIXED - {1}, ""),
        (col(QMixed.c.mixed).is_(None), "bc"),
        ((QMixed.c.either == 5) & (QMixed.c.key == "a"), "a"),
    ):
        found = store.exec(select(QMixed).where(condition))
        assert sorted(o.key for o in found) == list(expected)

    # Not in order, which the JSON of values of several types has none of
    with pytest.raises(UnsupportedTypeError, match="either can only be compared"):
        store.exec(select(QMixed).where(col(QMixed.c.either) > 3))
    with pytest.raises(TypeError, match="Cannot compare 5.5 with either"):
        store.exec(select(QMixed).where(QMixed.c.either == 5.5))


def test_objects_of_any_of_several_classes(db):
    QBroker(name="USCo").write(db)
    both = columns(QParty, QBroker)
    found = db.exec(select(QParty, QBroker).where(both.name == "USCo"))
    assert sorted(type(o).__name__ for o in found) == ["QBroker", "QParty"]
    assert len(db.exec(select(QParty, QBroker))) == 4
    # A field which only one of them has is null of the other
    rated = select(QParty, QBroker).where(lambda either: cast(Any, either).rating == 5)
    assert db.exec(rated) == [US]
    # And a stand-in is for the classes selected
    with pytest.raises(TypeError, match="QParty.country is not a field of QBroker"):
        db.exec(select(QParty, QBroker).where(party.country == "USA"))


def test_embedded_types_sql_cannot_compare(db, store_kind):
    query = select(QParty).where(party.address.opened == dt.date(2020, 1, 1))
    if store_kind in (*PARQUET, "Json"):
        assert names(db.exec(query)) == {"Belgo"}
    else:
        with pytest.raises(UnsupportedTypeError, match="address.opened"):
            db.exec(query)


def ordered_names(objects) -> list[str]:
    return [getattr(o, "name", None) or o.trade_id for o in objects]


@pytest.mark.parametrize(
    ("order", "expected"),
    [
        (lambda: [party.name], ["Belgo", "UKCo", "USCo"]),
        (lambda: [col(party.name).desc()], ["USCo", "UKCo", "Belgo"]),
        (lambda: [col(party.name).asc()], ["Belgo", "UKCo", "USCo"]),
        # Those with the same rating, by name
        (lambda: [party.rating, party.name], ["Belgo", "UKCo", "USCo"]),
        (lambda: [col(party.rating).desc(), party.name], ["USCo", "Belgo", "UKCo"]),
        (lambda: [col(party.rating).desc(), col(party.name).desc()], ["USCo", "UKCo", "Belgo"]),
        (lambda: [party.sector, col(party.name).desc()], ["UKCo", "Belgo", "USCo"]),
        # None is last, whichever way the others are ordered, unless asked to be first
        (lambda: [party.since, party.name], ["Belgo", "UKCo", "USCo"]),
        (lambda: [col(party.since).desc(), party.name], ["Belgo", "UKCo", "USCo"]),
        (lambda: [col(party.since).nulls_first(), party.name], ["UKCo", "USCo", "Belgo"]),
        (lambda: [col(party.since).desc().nulls_first(), col(party.name).desc()], ["USCo", "UKCo", "Belgo"]),
        (lambda: [col(party.since).desc().nulls_last(), party.name], ["Belgo", "UKCo", "USCo"]),
        # Of an embedded object, and of a referenced one
        (lambda: [party.address.city], ["Belgo", "UKCo", "USCo"]),
        (lambda: [col(party.address.floor).nulls_first(), col(party.name).desc()], ["USCo", "UKCo", "Belgo"]),
        (lambda: [party.parent.name], ["USCo", "UKCo", "Belgo"]),
        (lambda: [col(party.parent.parent.name).nulls_first(), party.name], ["Belgo", "USCo", "UKCo"]),
        # By what is computed of fields
        (lambda: [col(party.rating) * -1, party.name], ["USCo", "Belgo", "UKCo"]),
        (lambda: [sa.func.length(party.country), party.name], ["UKCo", "USCo", "Belgo"]),
        # By functions given the stand-in: which may return several
        (lambda: [lambda p: col(p.rating).desc(), lambda p: p.name], ["USCo", "Belgo", "UKCo"]),
        (lambda: [lambda p: (col(p.rating).desc(), p.name)], ["USCo", "Belgo", "UKCo"]),
    ],
)  # fmt: skip
def test_order_by(db, order, expected):
    assert ordered_names(db.exec(select(QParty).order_by(*order()))) == expected


def test_order_of_those_meeting_conditions(db):
    by_parent = select(QTrade).where(trade.notional < 25).order_by(
        col(trade.party.parent.name).desc()
    )  # fmt: skip
    assert db.exec(by_parent) == [T2, T1]
    # Each is added to those before
    in_turn = select(QParty).order_by(col(party.rating).desc()).order_by(party.name)
    assert ordered_names(db.exec(in_turn)) == ["USCo", "Belgo", "UKCo"]
    # And a select is not changed by what is made of it
    by_name = select(QParty).order_by(party.name)
    assert by_name.limit(1).offset(1).where(party.rating == 3) is not by_name
    assert ordered_names(db.exec(by_name)) == ["Belgo", "UKCo", "USCo"]


def test_limit_and_offset(db):
    by_name = select(QParty).order_by(party.name)
    assert ordered_names(db.exec(by_name.limit(2))) == ["Belgo", "UKCo"]
    assert ordered_names(db.exec(by_name.offset(1))) == ["UKCo", "USCo"]
    assert ordered_names(db.exec(by_name.limit(1).offset(1))) == ["UKCo"]
    assert ordered_names(db.exec(by_name.limit(5).offset(2))) == ["USCo"]
    assert db.exec(by_name.limit(0)) == []
    assert db.exec(by_name.offset(3)) == []
    # No limit, as before one was given
    assert len(db.exec(by_name.limit(1).limit(None))) == 3
    # Of those meeting the conditions
    rated = by_name.where(party.rating == 3)
    assert ordered_names(db.exec(rated.limit(1).offset(1))) == ["UKCo"]


def test_pages_with_no_order_are_in_that_of_ids(db):
    by_id = sorted([BE, US, UK], key=lambda p: str(p.object_id))
    pages = [db.exec(select(QParty).limit(2).offset(skipped)) for skipped in (0, 2)]
    assert [*pages[0], *pages[1]] == by_id
    # As are objects with the same value of what they are ordered by
    same = select(QParty).order_by(lambda p: col(p.country).is_(None))
    assert db.exec(same) == by_id
    assert db.exec(same.limit(1).offset(1)) == by_id[1:2]


def test_limit_is_of_latest_versions_not_deleted(db):
    before = dt.datetime.now(dt.UTC)
    QParty(name="USCo", country="USA", rating=1).write(db)
    UK.del_(db)
    by_rating = select(QParty).order_by(party.rating, party.name)
    assert ordered_names(db.exec(by_rating)) == ["USCo", "Belgo"]
    assert ordered_names(db.exec(by_rating.limit(2).offset(1))) == ["Belgo"]
    # As of before, by what they then were
    assert ordered_names(db.exec(by_rating.limit(2), entry_time=before)) == ["Belgo", "UKCo"]  # fmt: skip
    # Deleted, it may still be ordered by, as it may be compared: read resolves the reference
    by_party = select(QTrade).order_by(col(trade.party.country).desc())
    assert ordered_names(db.exec(by_party.limit(2))) == ["T1", "T2"]


def test_order_of_objects_of_several_classes(db):
    db.write([QBroker(name="Mid"), QBroker(name="Zed")])
    both = columns(QParty, QBroker)
    every = select(QParty, QBroker).order_by(both.name)
    assert ordered_names(db.exec(every)) == ["Belgo", "Mid", "UKCo", "USCo", "Zed"]
    assert ordered_names(db.exec(every.limit(2).offset(1))) == ["Mid", "UKCo"]
    assert ordered_names(db.exec(every.where(both.name > "N").limit(2))) == ["UKCo", "USCo"]  # fmt: skip
    # A field which only one of them has is null of the others, so they are last
    rated = select(QBroker, QParty).order_by(
        lambda either: (col(cast(Any, either).rating).desc(), either.name)
    )
    assert ordered_names(db.exec(rated)) == ["USCo", "Belgo", "UKCo", "Mid", "Zed"]
    # As it is if only the last of several has it
    last = select(QBroker, QTrade, QParty).order_by(
        lambda any_of: (cast(Any, any_of).rating, col(cast(Any, any_of).country).desc())
    )
    assert ordered_names(db.exec(last.limit(3))) == ["UKCo", "Belgo", "USCo"]
    assert len(db.exec(last)) == 8
    # Or if none has any objects persisted
    assert db.exec(select(QSlots, QValidating).order_by(lambda s: s.value).limit(1)) == []  # fmt: skip
    assert ordered_names(db.exec(select(QSlots, QParty).order_by(lambda s: s.key, lambda s: cast(Any, s).name))) == ["Belgo", "UKCo", "USCo"]  # fmt: skip


def test_ordered_by_a_field_of_another_type_in_each_class(db):
    db.write([QRanked(key="r"), QGraded(key="g")])
    by_rank = select(QRanked, QGraded).order_by(lambda either: either.rank)
    with pytest.raises(TypeError, match="rank is of another type in each of the classes selected"):  # fmt: skip
        db.exec(by_rank)
    # Which matters only if objects of each are persisted
    assert db.exec(select(QRanked, QModel).order_by(lambda either: either.key)) == [QRanked(key="r")]  # fmt: skip


def test_what_cannot_be_ordered_by(db, store_kind):
    for held in (party.address, party.parent, party):
        with pytest.raises(TypeError, match="Not a field of a stand-in"):
            select(QParty).order_by(held)
    with pytest.raises(TypeError, match="to order by: QParty.address"):
        select(QParty).order_by(lambda p: p.address)
    with pytest.raises(TypeError, match="Not a field of a stand-in"):
        select(QUnregistered).order_by(QUnregistered.value)
    # A collection, and a field with no Arrow type, which a store holds as JSON if it can hold it
    unordered: list[tuple[Any, Any]] = [(QKennel(key="k"), kennel.tags)]
    if store_kind not in PARQUET:
        unordered.append((QMixed(key="m"), QMixed.c.either))
    for obj, field in unordered:
        obj.write(db)
        with pytest.raises(UnsupportedTypeError, match="cannot be ordered by"):
            db.exec(select(type(obj)).order_by(field))
    with pytest.raises(TypeError, match="QParty.country is not a field of QTrade"):
        db.exec(select(QTrade).order_by(party.country))
    for count in (-1, 1.5, "2"):
        with pytest.raises(ValueError, match="Not a number of objects"):
            select(QParty).limit(cast(Any, count))
        with pytest.raises(ValueError, match="Not a number of objects"):
            select(QParty).offset(cast(Any, count))


def test_not_conditions():
    # A class's own attribute for a field is not a column: but its default, if it has one
    with pytest.raises(TypeError, match="Not a condition"):
        select(QUnregistered).where(QUnregistered.value == 5)
    with pytest.raises(TypeError, match="embedded QAddress"):
        select(QParty).where(party.address == BE.address)
    with pytest.raises(TypeError, match="not the objects"):
        select(QParty).where(party == BE)
    with pytest.raises(AttributeError, match="QParty has no field 'nme'"):
        _ = trade.party.nme  # pyright: ignore[reportAttributeAccessIssue]


def test_field_of_another_class(db):
    with pytest.raises(TypeError, match="QParty.country is not a field of QTrade"):
        db.exec(select(QTrade).where(party.country == "USA"))
    with pytest.raises(TypeError, match="embedded QAddress"):
        db.exec(select(QParty).where(col(party.address).is_(BE.address)))


def test_stores_not_supporting_queries():
    with pytest.raises(NotImplementedError, match="does not support queries"):
        PersistableStoreBase().exec(select(QParty))
