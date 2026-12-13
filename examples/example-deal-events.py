"""An event-sourced deal with several kinds of state. See pyrsistable.events.

The deal is a bond purchase. Where the calendar in example-calendar-events.py has one state, a deal has three, each
with its own timeline of events:

- Its terms: created with the deal, then amended. A mistaken amendment is deleted rather than amended back.
- Its positions: every event restates all of them, so only the latest event is needed to know them.
- Its feeds: for each downstream system, the number of the terms event that was last sent to it. Comparing that
  with the latest terms event tells us when the deal needs sending again.

The desk's store holds the deal. Our own store sits in front of it, for changes we expect that the desk has not yet
booked.
"""  # noqa: N999

import datetime as dt
from tempfile import TemporaryDirectory
from typing import TypedDict

from pyrsistable import (
    FSStore,
    PersistableStore,
    TypeRegistry,
    UnionStore,
)
from pyrsistable.events import Timelined


class DealTerms(TypedDict, total=False):
    price: float
    settles: dt.date


class DealState(TypedDict, total=False):
    terms: DealTerms
    references: dict[str, str]
    """External identifiers by type, e.g. {"ISIN": "US369604BQ57"}"""


class PositionState(TypedDict, total=False):
    positions: dict[str, float]
    """Quantity held in each book"""


class FeedState(TypedDict, total=False):
    fed: dict[str, int]
    """For each system, the number of the terms event last sent to it"""


class Deal(Timelined[DealState, PositionState, FeedState]): ...


TypeRegistry().register("Deal", Deal)


def feed(deal: Deal, store: PersistableStore, system: str, effective_time: dt.datetime):
    """Sends the deal's terms to a system if they have changed since last sent, and records that it did"""
    feeds = deal.timeline[FeedState](store)
    latest = deal.timeline(store).active()[-1].number
    if feeds.state().get("fed", {}).get(system) != latest:
        fed: FeedState = {"fed": {system: latest}}
        if feeds.events():
            feeds.amend(fed, effective_time=effective_time)
        else:
            feeds.create(fed, effective_time=effective_time)
        print(f"  fed to {system}, as of event {latest}")


def show(title: str, deal: Deal, store: PersistableStore):
    print(f"\n{title}")
    state = deal.timeline(store).state()
    cancelled = " (cancelled)" if deal.timeline(store).cancelled() else ""
    print(f"  terms:     {state.get('terms')}{cancelled}")
    print(
        f"  positions: {deal.timeline[PositionState](store).state().get('positions')}"
    )


def on(day: int, month: int, hour: int = 9) -> dt.datetime:
    return dt.datetime(2023, month, day, hour, tzinfo=dt.UTC)


def main():
    with TemporaryDirectory() as desk_dir, TemporaryDirectory() as our_dir:
        desk = FSStore(f"file://{desk_dir}")
        # Our own store in front of the desk's
        ours = UnionStore(FSStore(f"file://{our_dir}"), desk)
        deal = Deal("GE-10Y")
        terms, positions = deal.timeline(desk), deal.timeline[PositionState](desk)

        # --- The terms: create, amend, then delete the amendment
        terms.create(
            {
                "terms": {"price": 98.5, "settles": dt.date(2023, 1, 12)},
                "references": {"ISIN": "US369604BQ57"},
            },
            effective_time=on(10, 1),
        )
        positions.create({"positions": {"RATES": 10e6}}, effective_time=on(10, 1))
        show("10 January: bought 10MM at 98.5", deal, desk)
        feed(deal, desk, "settlement", on(10, 1, 10))

        amended = terms.amend({"terms": {"price": 98.6}}, effective_time=on(10, 1, 11))
        show(
            "...the client says 98.6, so we amend, and the deal needs sending again",
            deal,
            desk,
        )
        feed(deal, desk, "settlement", on(10, 1, 12))

        terms.delete(amended, effective_time=on(11, 1))
        show(
            "11 January: the client says 98.5 after all, so we delete the amendment",
            deal,
            desk,
        )
        feed(deal, desk, "settlement", on(11, 1, 10))
        feed(deal, desk, "settlement", on(11, 1, 11))  # Nothing to feed
        print("\n   The history of its terms:")
        for event in terms.events():
            effective = event.object_effective_time
            print(
                f"     {event.number} {effective:%d %b %H:%M}: {type(event).__name__}"
            )

        # --- The positions: each event restates all of them
        positions.create(
            {"positions": {"RATES": 6e6, "CREDIT": 4e6}},
            restate=True,
            effective_time=on(15, 3),
        )
        show(
            "15 March: 4MM moves to another book, so the positions are restated",
            deal,
            desk,
        )

        # --- A change we expect, recorded in our own store
        expected = deal.timeline[PositionState](ours)
        expected.create(
            {"positions": {"RATES": 11e6, "CREDIT": 4e6}},
            restate=True,
            provisional=True,
            effective_time=on(20, 3),
        )
        show(
            "20 March: we expect an upsize to 15MM and record it in our own store",
            deal,
            ours,
        )
        show("...the desk's store does not show it", deal, desk)
        positions.create(
            {"positions": {"RATES": 8e6, "CREDIT": 4e6}},
            restate=True,
            effective_time=on(21, 3),
        )
        show(
            "21 March: the desk books 12MM. Ours was provisional, so it gives way",
            deal,
            ours,
        )

        # --- Cancel the deal, then delete the cancellation
        cancel = terms.cancel(effective_time=on(1, 4))
        show("1 April: the deal is cancelled. Its terms are unchanged", deal, desk)
        terms.delete(cancel, effective_time=on(2, 4))
        show("2 April: that was a mistake, so the cancellation is deleted", deal, desk)


if __name__ == "__main__":
    main()
