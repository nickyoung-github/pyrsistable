"""Working out states from a store's table of events (see event): the statements which read it, and how what they
find in each store of a union is put together."""

import datetime as dt
import json
from collections.abc import Callable, Sequence
from functools import reduce
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.expression import ColumnElement, FunctionElement

from .event import Json, _with, _without, key_path

# The timelines a statement reads: those of one class of object and one state, by the names of their objects. They
# are given as their timeline_type, their state_type and the names
type Timelines = tuple[str, str, Sequence[str]]

# One row of what fold finds: the timeline's name, the run, what to do ("remove", "dict", "set" or "replay"), the path to do
# it at (for "replay", the object_id of the event to run), and the value to set, as JSON
type Step = tuple[str, int, str, str, str | None]


class _beneath(FunctionElement):
    """Whether one path is at or beneath another, i.e. starts with it"""

    inherit_cache = True
    type = sa.Boolean()


@compiles(_beneath)
def _starts_with(element: Any, compiler: Any, **kw: Any) -> str:
    # Written this way, duckdb's postgres extension can hand the whole statement to PostgreSQL. It does not if the
    # test is written with substr or left
    return f"starts_with({compiler.process(element.clauses, **kw)})"


@compiles(_beneath, "sqlite")
def _substr(element: Any, compiler: Any, **kw: Any) -> str:
    # SQLite has no starts_with
    path, other = (compiler.process(clause, **kw) for clause in element.clauses)
    return f"(substr({path}, 1, length({other})) = {other})"


def _as_of(
    table: sa.FromClause,
    effective_time: dt.datetime = dt.datetime.max,
    entry_time: dt.datetime = dt.datetime.max,
) -> list[ColumnElement[bool]]:
    """The rows as of the times. A time of max is no limit, and being naive could not be compared with the times
    stored anyway"""
    c = table.c
    times = ((c._effective_time, effective_time), (c._entry_time, entry_time))
    return [column <= time for column, time in times if time != dt.datetime.max]


def _where(
    table: sa.FromClause, timelines: Timelines, *times: dt.datetime
) -> list[ColumnElement[bool]]:
    """The rows of the timelines, as of the times"""
    c = table.c
    timeline_type, state_type, names = timelines
    return [
        c.timeline_type == timeline_type,
        c.state_type == state_type,
        c.timeline_name.in_(names),
        *_as_of(table, *times),
    ]


def every(table: sa.FromClause, timelines: Timelines) -> sa.Select:
    """Every row of the timelines, an event's together and in order"""
    c = table.c
    return (
        sa.select(table)
        .where(*_where(table, timelines))
        .order_by(c.timeline_name, c.number, c.event_id, c.row)
    )


def numbered(
    table: sa.FromClause, timelines: Timelines, numbers: Sequence[int]
) -> sa.Select:
    """The events of the timelines which have any of the numbers: each as its timeline's name and its number. A
    timeline has one event of each number, so these are what a writer of those numbers would clash with"""
    c = table.c
    return sa.select(c.timeline_name, c.number).where(
        *_where(table, timelines), c.row == 0, c.number.in_(numbers)
    )


def latest(
    table: sa.FromClause,
    timeline_type: str,
    names: Sequence[str] | None,
    *times: dt.datetime,
) -> sa.Select:
    """The event last written of each object of a class, as of the times, whichever of its states it is of: as the
    object's name, and when and by whom the event was written. So an object is found if it has any event.

    names: those of the objects wanted, or None for every object of the class
    """
    c = table.c
    place = sa.func.row_number().over(
        partition_by=c.timeline_name, order_by=(c._entry_time.desc(), c.number.desc())
    )
    events = (
        sa.select(
            c.timeline_name,
            c._entry_time,
            c._effective_time,
            c._user,
            c._host,
            place.label("place"),
        )
        .where(
            c.timeline_type == timeline_type,
            c.row == 0,
            *(() if names is None else (c.timeline_name.in_(names),)),
            *_as_of(table, *times),
        )
        .subquery("events")
    )
    return sa.select(*list(events.c)[:5]).where(events.c.place == 1)


def heads(table: sa.FromClause, timelines: Timelines, *times: dt.datetime) -> sa.Select:
    """The events which decide which others count, as of the times: those which withdraw another or cancel their
    timeline, and those which are provisional. Each as its timeline's name, object_id, number, action, the event it
    withdraws and whether it is provisional"""
    c = table.c
    return sa.select(
        c.timeline_name, c.event_id, c.number, c.action, c.target, c.provisional
    ).where(
        *_where(table, timelines, *times),
        c.row == 0,
        sa.or_(c.action.in_(("withdraw", "cancel")), c.provisional),
    )


def fold(
    table: sa.FromClause,
    timelines: Timelines,
    withdrawn: Sequence[str],
    *times: dt.datetime,
) -> sa.CompoundSelect:
    """The state of each timeline in one store, as of the times, as steps to make it by (see Step and states).

    withdrawn: the object_ids of the events which do not count

    The events of a timeline are split into runs by those which need Python (their first row's action is "replay"):
    a run is the events between one of those and the next. Each run is folded on its own. Of its rows, the last to
    set or remove each value stands, unless a later row removed or replaced something above it.
    """
    c = table.c
    standing = (
        sa.select(
            # Named by its object alone from here on, as the timelines are of one class and one state
            c.timeline_name.label("timeline"),
            c.number,
            c.event_id,
            c.action,
            c.path,
            c.parent,
            c.value,
        )
        .where(
            *_where(table, timelines, *times),
            c.action.in_(("set", "remove", "replay")),
            *((c.event_id.not_in(withdrawn),) if withdrawn else ()),
        )
        .cte("standing")
    )
    s = standing.c
    # Removing the whole state is what a Created does first: nothing before the last of them matters
    created = (
        sa.select(s.timeline, sa.func.max(s.number).label("number"))
        .where(s.action == "remove", s.path == "")
        .group_by(s.timeline)
        .cte("created")
    )
    since = (
        sa.select(standing)
        .select_from(standing.outerjoin(created, created.c.timeline == s.timeline))
        .where(s.number >= sa.func.coalesce(created.c.number, 0))
        .cte("since")
    )
    n = since.c
    # A row's run is how many events which need Python are before it. Numbered with a window: counted in a subquery,
    # PostgreSQL reads the events again for every row
    run = sa.func.coalesce(
        sa.func.sum(sa.case((n.action == "replay", 1), else_=0)).over(
            partition_by=n.timeline, order_by=n.number, range_=(None, -1)
        ),
        0,
    )
    numbered = sa.select(since, run.label("run")).cte("numbered")
    live = (
        sa.select(numbered).where(numbered.c.action.in_(("set", "remove"))).cte("live")
    )
    v = live.c
    # The last row of each path. An event which replaces a value removes it, then sets it: the set is the later
    place = sa.func.row_number().over(
        partition_by=(v.timeline, v.run, v.path),
        order_by=(v.number.desc(), v.action.desc()),
    )
    ranked = sa.select(live, place.label("place")).cte("ranked")
    k, later = ranked.c, live.alias("later").c
    overridden = sa.exists().where(
        later.timeline == k.timeline,
        later.run == k.run,
        later.number > k.number,
        later.path != k.path,
        sa.or_(
            # Something above it was removed or replaced
            _beneath(k.path, later.path),
            # Or something was set beneath it, so it is now a dict
            sa.and_(later.action == "set", _beneath(later.path, k.path)),
        ),
    )
    stands = (
        sa.select(k.timeline, k.run, k.path, k.value)
        .where(k.place == 1, k.action == "set", ~overridden)
        .cte("stands")
    )

    # The dicts which a removal may have emptied. One is still there, as {}, if something was set beneath it and
    # nothing since has removed or replaced the dict itself: removing what it held does not remove it. Found by
    # joins: as subqueries within a subquery, PostgreSQL reads the events again for every row
    emptied = (
        sa.select(v.timeline, v.run, v.parent)
        .where(v.action == "remove", v.parent != "")
        .distinct()
        .cte("emptied")
    )
    e = emptied.c

    def last(name: str, *conditions: Callable[[Any], ColumnElement[bool]]) -> sa.CTE:
        rows = live.alias(f"{name}_rows")
        r = rows.c
        return (
            sa.select(
                e.timeline, e.run, e.parent, sa.func.max(r.number).label("number")
            )
            .select_from(
                emptied.join(rows, sa.and_(r.timeline == e.timeline, r.run == e.run))
            )
            .where(*(condition(r) for condition in conditions))
            .group_by(e.timeline, e.run, e.parent)
            .cte(name)
        )

    within = last(
        "within",
        lambda r: r.action == "set",
        lambda r: r.path != e.parent,
        lambda r: _beneath(r.path, e.parent),
    )
    above = last("above", lambda r: _beneath(e.parent, r.path))
    w, a = within.c, above.c
    kept = (
        sa.select(w.timeline, w.run, _text("dict"), w.parent, _NO_VALUE)
        .select_from(
            within.outerjoin(
                above,
                sa.and_(a.timeline == w.timeline, a.run == w.run, a.parent == w.parent),
            )
        )
        .where(w.number >= sa.func.coalesce(a.number, -1))
    )

    # What a run removes of the state before it, from a run or a store behind: every path it touched which does not
    # stand in it
    removed = (
        sa.select(v.timeline, v.run, _text("remove"), v.path, _NO_VALUE)
        .where(
            ~sa.exists().where(
                stands.c.timeline == v.timeline,
                stands.c.run == v.run,
                stands.c.path == v.path,
            )
        )
        .distinct()
    )
    # The events which need Python, each after the run it ends
    replayed = sa.select(
        numbered.c.timeline,
        numbered.c.run,
        _text("replay"),
        numbered.c.event_id,
        _NO_VALUE,
    ).where(numbered.c.action == "replay")
    set_ = sa.select(
        stands.c.timeline, stands.c.run, _text("set"), stands.c.path, stands.c.value
    )
    return sa.union_all(set_, kept, removed, replayed)


def _text(value: str) -> ColumnElement[str]:
    # Written into the statement: a database cannot tell the type of a parameter which is only selected
    return sa.literal_column(f"'{value}'", sa.String())


_NO_VALUE = sa.cast(sa.null(), sa.Text())


def states(
    folded: Sequence[Sequence[Step]], replay: Callable[[str, Json, str], Json]
) -> dict[str, Json]:
    """The state of each timeline, by its name, from what fold found in each store of a union, the store furthest
    back first.

    replay: runs an event which needs Python, given its timeline's name, the state before it and its object_id
    """
    patches: dict[str, dict[tuple[int, int], list[tuple[str, str, str | None]]]] = {}
    for layer, steps in enumerate(folded):
        for timeline, run, action, path, value in steps:
            patches.setdefault(timeline, {}).setdefault((layer, run), []).append(
                (action, path, value)
            )
    found: dict[str, Json] = {}
    for timeline, runs in patches.items():
        state: Json = {}
        # A store's events are applied after those of the stores behind it, and a run after those before it
        for _, patch in sorted(runs.items()):
            # In this order: what the run removes of the state before it, then the dicts it leaves and the values it
            # sets, then the event which ended it
            for wanted in ("remove", "dict", "set", "replay"):
                for action, key, value in patch:
                    if action != wanted:
                        continue
                    if action == "replay":
                        state = replay(timeline, state, key)
                    elif (path := key_path(key)) and action == "set":
                        state = _with(state, path, json.loads(value or "null"))
                    elif action == "remove":
                        state = _without(state, path) if path else {}
                    elif not isinstance(reduce(_held, path, state), dict):
                        state = _with(state, path, {})
        found[timeline] = state
    return found


def _held(state: Any, step: str) -> Any:
    # What a state holds under a key: nothing, if it is not a dict
    return state.get(step) if isinstance(state, dict) else None
