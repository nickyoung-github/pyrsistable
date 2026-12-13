"""Makes a store of sample objects, then starts the viewer service and opens the viewer on it. See
pyrsistable.explorer_service and viewer/README.md.

Run it from the repository's root:

    uv run --extra test python examples/example-viewer.py

The objects are those of example-query.py: trades, each referring to a counterparty and holding a bond or a swap,
and brokers. There are enough trades to scroll through. A few things are set up to try in the viewer:

- Double-click a trade's counterparty to go to it.
- Right-click the counterparty Acme, or the trade T2, and show its history: each has been changed since it was
  written.
- Right-click the calendar XLON and show its events. Its holidays are built from them (see
  example-calendar-events.py).

The viewer app is built first if it has not been, or if its source has changed since. That needs npm. Without it,
only the service is started, at http://127.0.0.1:8000/docs.
"""  # noqa: N999

import argparse
import datetime as dt
import shutil
import subprocess
import webbrowser
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Timer
from typing import TypedDict

from pyrsistable import (
    DiscriminatedUnion,
    FSStore,
    Identifiable,
    IdField,
    PersistableStore,
    RecordFormat,
    Reference,
    TypeRegistry,
)
from pyrsistable.events import Timelined
from pyrsistable.explorer_service import serve

VIEWER = Path(__file__).parent.parent / "viewer"


@dataclass(frozen=True, kw_only=True)
class Address:
    """Embedded in what holds it: not persisted of itself"""

    city: str
    country: str


@dataclass(frozen=True, kw_only=True)
class Counterparty(Identifiable):
    name: IdField[str]
    address: Address
    rating: int = 3


@dataclass(frozen=True, kw_only=True)
class Broker(Identifiable):
    name: IdField[str]


@dataclass(frozen=True, kw_only=True)
class Bond:
    currency: str
    coupon: float


@dataclass(frozen=True, kw_only=True)
class Swap:
    currency: str
    tenor: str


@dataclass(frozen=True, kw_only=True)
class Trade(Identifiable):
    trade_id: IdField[str]
    counterparty: Reference[Counterparty]
    instrument: DiscriminatedUnion[Bond, Swap]
    notional: float
    traded: dt.date


class CalendarState(TypedDict, total=False):
    holidays: dict[dt.date, str]
    """Holiday dates and their names"""


class Calendar(Timelined[CalendarState]): ...


for _typ in (Counterparty, Broker, Trade, Calendar):
    TypeRegistry().register(_typ.__name__, _typ)

PLACES = (
    ("Acme", "Ghent", "Belgium"),
    ("Ajax", "Leeds", "UK"),
    ("Apex", "Lyon", "France"),
    ("Atlas", "Turin", "Italy"),
    ("Aurora", "Bergen", "Norway"),
    ("Axiom", "Porto", "Portugal"),
)


def fill(store: PersistableStore):
    """Writes the sample objects"""
    parties = [
        Counterparty(
            name=name, address=Address(city=city, country=country), rating=1 + i % 5
        )
        for i, (name, city, country) in enumerate(PLACES)
    ]
    acme, ajax = parties[:2]
    trades = [
        # The three trades of example-query.py
        Trade(
            trade_id="T1",
            counterparty=acme,
            instrument=Bond(currency="EUR", coupon=0.05),
            notional=10e6,
            traded=dt.date(2026, 1, 5),
        ),
        Trade(
            trade_id="T2",
            counterparty=ajax,
            instrument=Swap(currency="GBP", tenor="5Y"),
            notional=25e6,
            traded=dt.date(2026, 1, 6),
        ),
        Trade(
            trade_id="T3",
            counterparty=ajax,
            instrument=Bond(currency="GBP", coupon=0.04),
            notional=1e6,
            traded=dt.date(2026, 1, 7),
        ),
        # ...and enough more to scroll through
        *(
            Trade(
                trade_id=f"T{i}",
                counterparty=parties[i % len(parties)],
                instrument=Swap(
                    currency=("EUR", "GBP", "USD")[i % 3], tenor=f"{i % 9 + 1}Y"
                )
                if i % 4 == 0
                else Bond(currency=("EUR", "GBP", "USD")[i % 3], coupon=(i % 11) / 200),
                notional=1e6 * (1 + i * 7 % 40),
                traded=dt.date(2026, 1, 1) + dt.timedelta(days=i % 300),
            )
            for i in range(4, 301)
        ),
    ]
    # The counterparties are written too, as the trades refer to them
    store.write([*trades, *(Broker(name=name) for name in ("Abacus", "Beacon"))])

    # Some history: Acme moves, and is then upgraded. T2 is increased
    moved = replace(acme, address=Address(city="Paris", country="France"))
    moved.write(store)
    replace(moved, rating=5).write(store)
    replace(trades[1], notional=30e6).write(store)

    # A calendar, whose holidays are built from events
    holidays = Calendar("XLON").timeline(store)
    christmas, boxing, funeral = (
        dt.date(2022, 12, 25),
        dt.date(2022, 12, 26),
        dt.date(2022, 9, 19),
    )
    holidays.create(
        CalendarState(holidays={christmas: "Christmas Day", boxing: "Boxing Day"})
    )
    holidays.amend(
        CalendarState(holidays={funeral: "Bank Holiday for the State Funeral"})
    )
    mistaken = holidays.amend(CalendarState(holidays={boxing: "St Stephen's Day"}))
    holidays.delete(mistaken)
    holidays.remove(("holidays", christmas))  # The Grinch steals Christmas


def built_viewer() -> Path | None:
    """The folder holding the built viewer app. Builds it first if it has not been built, or if its source has
    changed since. None if it cannot be built, for want of npm."""
    built = VIEWER / "dist" / "index.html"
    changed = max(p.stat().st_mtime for p in (VIEWER / "src").rglob("*"))
    if built.exists() and built.stat().st_mtime >= changed:
        return built.parent
    if (npm := shutil.which("npm")) is None:
        print(
            "npm was not found, so the viewer app cannot be built: starting the service only"
        )
        return None
    if not (VIEWER / "node_modules").exists():
        print("Installing the viewer app's packages...")
        subprocess.run([npm, "install"], cwd=VIEWER, check=True)
    print("Building the viewer app...")
    subprocess.run([npm, "run", "build"], cwd=VIEWER, check=True)
    return built.parent


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open the viewer in a browser"
    )
    args = parser.parse_args()

    viewer = built_viewer()
    address = f"http://127.0.0.1:{args.port}"
    with TemporaryDirectory() as root:
        store = FSStore(f"file://{root}", record_format=RecordFormat.Parquet)
        fill(store)
        print(
            f"\nThe viewer is at {address}"
            if viewer
            else f"\nThe service is at {address}/docs"
        )
        print("Press Ctrl+C to stop\n")
        if viewer and not args.no_browser:
            # Once the service has had a moment to start
            Timer(1, webbrowser.open, [address]).start()
        serve(store, port=args.port, viewer=viewer)


if __name__ == "__main__":
    main()
