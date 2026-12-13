"""PersistableStoreBase's own behaviour, with its default _serialise and _validate"""

from typing import cast

from models import Counterparty, Deal, TradingBook

from pyrsistable import PersistableStoreBase


class ListStore(PersistableStoreBase):
    """Records in lists, in the order written: reads only the latest versions"""

    def __init__(self):
        super().__init__()
        self.records: dict[type, list[dict]] = {}

    def _read(self, by_type, effective_time, entry_time, every=False):
        ret = {}
        for typ, ids in by_type.items():
            latest = {}
            for record in self.records.get(typ, []):
                if record["_object_id"] in map(str, ids):
                    latest[record["_object_id"]] = record
            ret[typ] = list(latest.values())
        return ret

    def _write(self, batches, entry_time, expected, events=()):
        for typ, records in batches:
            self.records.setdefault(typ, []).extend(records)


def test_round_trip_with_references():
    store = ListStore()
    deal = Deal(
        deal_id="D",
        counterparty=Counterparty(name="Acme"),
        book=TradingBook(name="B"),
    )
    deal.write(store)
    assert Deal.read(store, deal_id="D") == deal
    # References are stored as ids
    assert store.records[Deal][0]["_data"]["counterparty"] == str(
        deal.counterparty.object_id
    )


def test_delete():
    store = ListStore()
    acme = Counterparty(name="Acme")
    acme.write(store)
    acme.del_(store)
    assert store.read([acme.object_id]) == {}
    assert [r["_active"] for r in store.records[Counterparty]] == [True, False]


def test_records_hold_what_they_reference():
    store = ListStore()
    acme, book = Counterparty(name="Acme"), TradingBook(name="B")
    deal = Deal(deal_id="D", counterparty=acme, book=book, others=(acme,))
    deal.write(store)
    # The ids of the objects referenced, once each
    (record,) = store.records[Deal]
    assert record["_references"] == sorted(map(str, (acme.object_id, book.object_id)))
    assert store.records[Counterparty][0]["_references"] == []
    # As does the record of its deletion, of what was persisted
    deal.del_(store)
    assert store.records[Deal][1]["_references"] == record["_references"]


def test_each_object_is_validated_once(monkeypatch):
    # After those it references, which it then holds: found by the ids its record has, not by validating it
    store = ListStore()
    acme, book = Counterparty(name="Acme"), TradingBook(name="B")
    deals = [
        Deal(deal_id=f"D{i}", counterparty=acme, book=book, others=(acme,))
        for i in range(2)
    ]
    store.write(deals)
    validated = []
    validate = store._validate

    def spy(typ, result, resolver):
        validated.append(typ)
        return validate(typ, result, resolver)

    monkeypatch.setattr(store, "_validate", spy)
    read = store.read([d.object_id for d in deals])
    assert read == {d.object_id: d for d in deals}
    assert sorted(t.__name__ for t in validated) == [
        "Counterparty",
        "Deal",
        "Deal",
        "TradingBook",
    ]
    # Those referenced before those referencing them
    assert {t.__name__ for t in validated[:2]} == {"Counterparty", "TradingBook"}
    first, second = (cast(Deal, deal) for deal in read.values())
    assert first.counterparty is second.counterparty
