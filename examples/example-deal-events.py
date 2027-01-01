"""An event-sourced deal with two kinds of state. See pyrsistable.events.

The deal is an interest rate swap with a client. Where the calendar in example-calendar-events.py has one state, a deal
has two, each with its own timeline of events:

- The deal itself: its book, terms and legs. It is created, then amended. A mistaken amendment is deleted rather than
  amended back. The legs are held by a name of their own, so an amendment changes only the legs it names.
- Its feed: the legs that were last sent to a downstream system. Comparing those with the deal's legs tells us when
  the deal needs sending again.

The desk's store holds the deal. Our own store sits in front of it, for changes we expect that the desk has not yet
booked.

The deal's positions are views (see pyrsistable.view): the quantity of its legs by instrument, and by book and
instrument. The store works them out from the rows of the events, for one deal or across every deal.
"""  # noqa: N999

import datetime as dt
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from typing import TypedDict

from pydantic_addons import DiscriminatedUnion

from pyrsistable import (
    FSStore,
    Identifiable,
    IdField,
    PersistableStore,
    Reference,
    TypeRegistry,
    UnionStore,
    Unique,
)
from pyrsistable.events import Timelined
from pyrsistable.view import View


@dataclass(frozen=True, kw_only=True)
class VanillaIRSwap(Unique):
    index: str
    effective_date: dt.date
    termination_date: dt.date
    fixed_rate: float
    notional: float


TypeRegistry().register("VanillaIRSwap", VanillaIRSwap)


@dataclass(frozen=True, kw_only=True)
class VanillaOption(Unique):
    underlying: str
    strike: float
    expiry: dt.date


TypeRegistry().register("VanillaOption", VanillaOption)


@dataclass(frozen=True, kw_only=True)
class TradingGroup(Identifiable):
    name: IdField[str]
    traders: tuple[str, ...]


TypeRegistry().register("TradingGroup", TradingGroup)


@dataclass(frozen=True, kw_only=True)
class TradingBook(Identifiable):
    name: IdField[str]
    group: Reference[TradingGroup]


TypeRegistry().register("TradingBook", TradingBook)


@dataclass(frozen=True, kw_only=True)
class Counterparty(Identifiable):
    name: IdField[str]
    contacts: tuple[str, ...]


TypeRegistry().register("Counterparty", Counterparty)


@dataclass(frozen=True, kw_only=True)
class CustomerBook(Identifiable):
    name: IdField[str]
    counterparty: Reference[Counterparty]


TypeRegistry().register("CustomerBook", CustomerBook)


@dataclass(frozen=True, kw_only=True)
class SalesBook(Identifiable):
    name: IdField[str]


TypeRegistry().register("SalesBook", SalesBook)


Instrument = DiscriminatedUnion[VanillaIRSwap, VanillaOption]


@dataclass(frozen=True, kw_only=True)
class Leg(Unique):
    book_to: Reference[SalesBook | CustomerBook]
    instrument: Reference[Instrument]
    quantity: float = 1.0
    """In millions"""


TypeRegistry().register("Leg", Leg)


class DealTerms(TypedDict, total=False):
    price: float
    settles: dt.date


class DealState(TypedDict, total=False):
    book: Reference[TradingBook | SalesBook]
    terms: DealTerms
    references: dict[str, str]
    """External identifiers by type, e.g. {"ISIN": "US369604BQ57"}"""
    legs: dict[str, Leg]
    """By a name of their own, e.g. client"""


class FeedState(TypedDict, total=False):
    system_name: str
    fed_legs: dict[str, Leg]
    """For each system, the legs that have been sent to it. Comparing this with the deal's legs tells us when it needs sending again."""


class Deal(Timelined[DealState, FeedState]):
    positions = View(Leg.c.quantity, by=(Leg.c.instrument,), state=DealState)
    """The quantity of the deal's legs, by instrument"""
    positions_by_book = View(
        Leg.c.quantity, by=(Leg.c.book_to, Leg.c.instrument), state=DealState
    )
    """The quantity of the deal's legs, by the book they are to, then by instrument"""


# class Deal(Timelined[DealState, FeedState]):
#     @partition
#     def book(self, store: PersistableStore) -> str:
#         """The book that owns the deal, used to partition the timeline of events"""
#         return self.timeline[DealState](store).state()["book"]


TypeRegistry().register("Deal", Deal)


def feed(deal: Deal, store: PersistableStore, system: str, effective_time: dt.datetime):
    """Sends the deal's legs to a system if they have changed since last sent, and records that it did"""
    feeds = deal.timeline[FeedState](store)
    legs = deal.timeline[DealState](store).state().get("legs", {})
    if feeds.state().get("fed_legs") != legs:
        # Restated, as the legs sent replace those sent before
        feeds.create(
            FeedState(system_name=system, fed_legs=legs),
            restate=True,
            effective_time=effective_time,
        )
        print(f"  fed to {system}")


def described(instrument: Instrument) -> str:
    if isinstance(instrument, VanillaIRSwap):
        return f"{instrument.index} swap at {instrument.fixed_rate:.2%}"
    return f"{instrument.underlying} option at {instrument.strike:g}"


def positions(sums: dict[Instrument, float]) -> str:
    return ", ".join(f"{q:g}MM {described(i)}" for i, q in sums.items()) or "none"


def show(title: str, deal: Deal, store: PersistableStore):
    print(f"\n{title}")
    state = deal.timeline[DealState](store).state()
    cancelled = " (cancelled)" if deal.timeline(store).cancelled() else ""
    print(f"  terms:     {state.get('terms')}{cancelled}")
    for name, leg in state.get("legs", {}).items():
        print(f"  {name + ':':10} {leg.quantity:g}MM to {leg.book_to.name}")
    print(f"  positions: {positions(deal.positions(store))}")


def on(day: int, month: int, hour: int = 9) -> dt.datetime:
    return dt.datetime(2023, month, day, hour, tzinfo=dt.UTC)


def main():
    with TemporaryDirectory() as desk_dir, TemporaryDirectory() as our_dir:
        desk = FSStore(f"file://{desk_dir}")
        # Our own store in front of the desk's
        ours = UnionStore(FSStore(f"file://{our_dir}"), desk)

        rates = TradingBook(
            name="RATES-1", group=TradingGroup(name="Rates", traders=("Ada", "Ben"))
        )
        acme = CustomerBook(
            name="ACME-1", counterparty=Counterparty(name="Acme", contacts=("Cy",))
        )
        sales = SalesBook(name="SALES-1")
        swap = VanillaIRSwap(
            index="SOFR",
            effective_date=dt.date(2023, 1, 12),
            termination_date=dt.date(2033, 1, 12),
            fixed_rate=0.0425,
            notional=1e6,
        )

        def leg(book: SalesBook | CustomerBook, quantity: float) -> Leg:
            return Leg(book_to=book, instrument=swap, quantity=quantity)

        deal = Deal("GE-10Y")
        terms = deal.timeline(desk)

        # --- Create, amend, then delete the amendment
        terms.create(
            DealState(
                book=rates,
                terms=DealTerms(price=98.5, settles=dt.date(2023, 1, 12)),
                references={"ISIN": "US369604BQ57"},
                legs={"client": leg(acme, 10)},
            ),
            effective_time=on(10, 1),
        )
        show("10 January: Acme pays fixed on 10MM", deal, desk)
        feed(deal, desk, "settlement", on(10, 1, 10))

        amended = terms.amend(
            DealState(legs={"client": leg(acme, 12)}), effective_time=on(10, 1, 11)
        )
        show(
            "...Acme says 12MM, so we amend, and the deal needs sending again",
            deal,
            desk,
        )
        feed(deal, desk, "settlement", on(10, 1, 12))

        terms.delete(amended, effective_time=on(11, 1))
        show(
            "11 January: Acme says 10MM after all, so we delete the amendment",
            deal,
            desk,
        )
        feed(deal, desk, "settlement", on(11, 1, 10))
        feed(deal, desk, "settlement", on(11, 1, 11))  # Nothing to feed
        print("\n   The history of the deal:")
        for event in terms.events():
            effective = event.object_effective_time
            print(
                f"     {event.number} {effective:%d %b %H:%M}: {type(event).__name__}"
            )

        # --- A change of the legs: an amendment sets the legs it names
        terms.amend(
            DealState(legs={"client": leg(acme, 6), "sales": leg(sales, 4)}),
            effective_time=on(15, 3),
        )
        show("15 March: 4MM moves to the sales book", deal, desk)

        # --- A change we expect, recorded in our own store
        deal.timeline(ours).amend(
            DealState(legs={"client": leg(acme, 11)}), effective_time=on(20, 3)
        )
        show(
            "20 March: we expect an upsize to 15MM and record it in our own store",
            deal,
            ours,
        )
        show("...the desk's store does not show it", deal, desk)
        terms.amend(DealState(legs={"client": leg(acme, 8)}), effective_time=on(21, 3))
        show(
            "21 March: the desk books 12MM. Theirs is the later event, so it wins",
            deal,
            ours,
        )

        # --- Cancel the deal, then delete the cancellation
        cancel = terms.cancel(effective_time=on(1, 4))
        show("1 April: the deal is cancelled, so it has no positions", deal, desk)
        terms.delete(cancel, effective_time=on(2, 4))
        show("2 April: that was a mistake, so the cancellation is deleted", deal, desk)

        # --- Views across every deal, worked out by the store
        option = VanillaOption(
            underlying="SPX", strike=4000, expiry=dt.date(2023, 6, 16)
        )
        Deal("SPX-JUN").timeline(desk).create(
            DealState(
                book=sales,
                legs={"client": Leg(book_to=acme, instrument=option, quantity=2)},
            ),
            effective_time=on(3, 4),
        )
        print(
            "\n3 April: Acme also buys 2MM of an option. The positions of every deal:"
        )
        for book, held in Deal.positions_by_book(desk).items():
            print(f"  {book.name + ':':10} {positions(held)}")
        print(
            f"  of ACME-1 alone: {positions(Deal.positions(desk, where=Leg.c.book_to == acme))}"
        )
        print(
            f"  ...as of 16 March: {positions(Deal.positions(desk, effective_time=on(16, 3)))}"
        )


if __name__ == "__main__":
    main()
