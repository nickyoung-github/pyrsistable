"""An event-sourced calendar, with local overrides on top of a central store. See pyrsistable.events.

An exchange's holiday calendar lives in a central store that we do not fully trust. We keep our own corrections in
a local store placed in front of it, using a UnionStore. The example shows:

- The central store creating the calendar with its holidays.
- Us adding a holiday we expect before the central store has it. The events of both stores are applied in the order
  they were written, so the latest wins: once the central store has the holiday, its name shows.
- Us removing a central holiday (the Grinch steals Christmas). It stays removed until the central store says
  something newer about it.
- Undoing a mistaken amendment by deleting it rather than amending back, so the history shows what happened.
"""  # noqa: N999

import datetime as dt
from tempfile import TemporaryDirectory
from typing import TypedDict

from pyrsistable import FSStore, TypeRegistry, UnionStore
from pyrsistable.events import StoredTimeline, Timelined


class CalendarState(TypedDict, total=False):
    holidays: dict[dt.date, str]
    """Holiday dates and their names"""


class Calendar(Timelined[CalendarState]): ...


TypeRegistry().register("Calendar", Calendar)


def show(
    title: str,
    timeline: StoredTimeline[CalendarState],
    effective_time: dt.datetime = dt.datetime.max,
):
    print(f"\n{title}")
    holidays = timeline.state(effective_time).get("holidays", {})
    for date, name in sorted(holidays.items()):
        print(f"  {date}: {name}")


def as_datetime(day: int, month: int = 12) -> dt.datetime:
    return dt.datetime(2022, month, day, 9, tzinfo=dt.UTC)


def main():
    with TemporaryDirectory() as central_dir, TemporaryDirectory() as local_dir:
        central = FSStore(f"file://{central_dir}")
        # Our local store in front of the central one. We read and write through this
        union = UnionStore(FSStore(f"file://{local_dir}"), central)

        cal = Calendar("ACME Exchange")
        theirs, ours = cal.timeline(central), cal.timeline(union)
        christmas, boxing, substitute = (
            dt.date(2022, 12, 25),
            dt.date(2022, 12, 26),
            dt.date(2022, 12, 27),
        )
        theirs.create(
            CalendarState(holidays={christmas: "Christmas Day", boxing: "Boxing Day"}),
            effective_time=as_datetime(1, 1),
        )
        show(
            "1 December: only the central store has events, so we see its calendar",
            ours,
        )

        # --- A holiday we expect, before the central store has it
        ours.amend(
            CalendarState(holidays={substitute: "Substitute for Christmas (expected)"}),
            effective_time=as_datetime(9),
        )
        show("9 December: we add the holiday we expect to our local store", ours)
        show("   ...the central store on its own does not have it", theirs)

        theirs.amend(
            CalendarState(holidays={substitute: "Christmas Day (substitute day)"}),
            effective_time=as_datetime(12),
        )
        show(
            "12 December: the central store adds it too. Theirs is the later event, so its name shows",
            ours,
        )
        show(
            "   ...and we can still see the calendar as we had it on 10 December",
            ours,
            as_datetime(10),
        )

        # --- Removing a central holiday: the Grinch steals Christmas
        ours.remove(("holidays", christmas), effective_time=as_datetime(14))
        show("14 December: the Grinch steals Christmas, so we remove 25 December", ours)
        theirs.amend(
            CalendarState(holidays={christmas: "Christmas"}),
            effective_time=as_datetime(15),
        )
        show(
            "15 December: the central store renames 25 December later, so it is back",
            ours,
        )

        # --- Undoing an amendment by deleting it
        mistaken = ours.amend(
            CalendarState(holidays={boxing: "St Stephen's Day"}),
            effective_time=as_datetime(20),
        )
        show("20 December: we rename Boxing Day by mistake", ours)
        ours.delete(mistaken, effective_time=as_datetime(21))
        show("21 December: we delete that amendment rather than amending back", ours)

        print("\nThe full history of both stores, in the order it was written")
        for event in ours.events():
            effective = event.object_effective_time
            print(f"  {effective:%d %b}: {type(event).__name__}")


if __name__ == "__main__":
    main()
