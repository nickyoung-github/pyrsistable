"""Working out states from a store's table of events (see event): the statements which read it, and how what they
find in each store of a union is put together.

In a union, the events of every store are applied in one order, that of their entry times (see Event). So one store
cannot work out a state alone, as another's events may come between its own. Instead each store leaves out the rows
which cannot count whatever comes between them (see reduced), and the rows left of every store are folded together
by duckdb, in memory (see merged)."""

import datetime as dt
import json
from collections.abc import Callable, Sequence
from functools import reduce
from typing import Any, NamedTuple

import duckdb
import pyarrow as pa
import sqlalchemy as sa
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.expression import ColumnElement, FunctionElement

from .event import Json, _with, _without, key_path
from .query import duckdb_sql

# The timelines a statement reads: those of one class of object and one state, by the names of their objects. They
# are given as their timeline_type, their state_type and the names: None for every object of the class
type Timelines = tuple[str, str, Sequence[str] | None]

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
    times = (("_effective_time", effective_time), ("_entry_time", entry_time))
    return [table.c[name] <= time for name, time in times if time != dt.datetime.max]


def _where(
    table: sa.FromClause, timelines: Timelines, *times: dt.datetime
) -> list[ColumnElement[bool]]:
    """The rows of the timelines, as of the times"""
    c = table.c
    timeline_type, state_type, names = timelines
    return [
        c.timeline_type == timeline_type,
        c.state_type == state_type,
        *((c.timeline_name.in_(names),) if names is not None else ()),
        *_as_of(table, *times),
    ]


class Withdrawn(NamedTuple):
    """Which events a store is to leave out because they were withdrawn, i.e. deleted.

    The store finds most of them itself: every event which one of its own withdrawals targets. Two exceptions are
    worked out from the heads of every store and given here. Both are usually few, which matters, as a long list of
    ids in a statement is slow to check every row against.
    """

    restored: Sequence[str] = ()
    """Events which a withdrawal targets but which count after all, as that withdrawal was itself withdrawn"""
    elsewhere: Sequence[str] = ()
    """Events withdrawn by another store of a union"""


def _standing(
    table: sa.FromClause,
    timelines: Timelines,
    withdrawn: Withdrawn | None,
    *times: dt.datetime,
) -> list[ColumnElement[bool]]:
    """The conditions that a row's event has not been withdrawn, as of the times. None: no event was"""
    if withdrawn is None:
        return []
    c = table.c
    withdrawals = table.alias("withdrawals")
    w = withdrawals.c
    restored, elsewhere = withdrawn
    # Not a correlated NOT EXISTS: PostgreSQL underestimates the withdrawals once the restored are left out, and
    # then compares every row with each of them. This it reads once and looks up by hash
    targets = sa.select(w.target).where(
        *_where(withdrawals, timelines, *times),
        w.row == 0,
        w.action == "withdraw",
        *((w.target.not_in(restored),) if restored else ()),
    )
    return [
        c.event_id.not_in(targets),
        *((c.event_id.not_in(elsewhere),) if elsewhere else ()),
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


def schemas(table: sa.FromClause, timeline_type: str, state_type: str) -> sa.Select:
    """The schemas recorded of a state, with their entry times: see Event"""
    c = table.c
    return sa.select(c.value, c._entry_time).where(
        c.timeline_type == timeline_type,
        c.state_type == state_type,
        c.action == "schema",
    )


def heads(table: sa.FromClause, timelines: Timelines, *times: dt.datetime) -> sa.Select:
    """The events which decide which others count, as of the times, and those with a step of their own: those which
    withdraw another, cancel their timeline or need Python. Each as its timeline's name, object_id, number, entry
    time, action and the event it withdraws"""
    c = table.c
    return sa.select(
        c.timeline_name, c.event_id, c.number, c._entry_time, c.action, c.target
    ).where(
        *_where(table, timelines, *times),
        c.row == 0,
        c.action.in_(("withdraw", "cancel", "replay")),
    )


def reduced(
    table: sa.FromClause,
    timelines: Timelines,
    withdrawn: Withdrawn,
    *times: dt.datetime,
) -> sa.Select:
    """The rows of the timelines in one store which may still count, as of the times, whatever the events of other
    stores of a union which come between them. Each as its timeline's name, object_id, number, entry time, action,
    path, parent and value.

    withdrawn: which events do not count

    A row cannot count once a later event of the same store sets a value at or above its path, as that replaces
    whatever was there. Nor once a later event removes a value at or above it, unless the row sets a value beneath
    the top of the state: setting it also made the dicts which hold it, and a removal leaves the dicts above what it
    removes. The timelines must have no events which need Python, as those need every row before them.
    """
    c = table.c
    rows = (
        sa.select(table)
        .where(
            *_where(table, timelines, *times),
            c.action.in_(("set", "remove")),
            *_standing(table, timelines, withdrawn, *times),
        )
        .cte("rows")
    )
    r, later = rows.c, rows.alias("later").c
    replaced = sa.exists().where(
        later.timeline_name == r.timeline_name,
        later.number > r.number,
        _beneath(r.path, later.path),
        sa.or_(
            later.action == "set",
            r.action == "remove",
            # A removal of the whole state or of a value at its top, above which there are no dicts but the state
            sa.func.coalesce(later.parent, "") == "",
        ),
    )
    return sa.select(
        r.timeline_name,
        r.event_id,
        r.number,
        r._entry_time,
        r.action,
        r.path,
        r.parent,
        r.value,
    ).where(~replaced)


# The rows which merged folds, as reduced finds them with each store's place in the union and its timelines' class
# and state added
_MERGED = pa.schema(
    [
        ("timeline_type", pa.string()),
        ("state_type", pa.string()),
        ("timeline_name", pa.string()),
        ("event_id", pa.string()),
        ("number", pa.int64()),
        ("action", pa.string()),
        ("path", pa.string()),
        ("parent", pa.string()),
        ("value", pa.string()),
    ]
)


def merged(
    found: Sequence[Sequence[tuple]],
    timelines: Timelines,
    statement: Callable[
        [sa.CompoundSelect], sa.Select | sa.CompoundSelect
    ] = lambda steps: steps,
) -> list[tuple]:
    """The state of each timeline in a union, as steps to make it by (see Step and states), from the rows which
    reduced found in each store of it, the store furthest back first.

    The events of every store are put in one order: that of their entry times, then of their stores, the store
    furthest back first, then of their numbers. Each row is then numbered by its event's place in that order, and
    the rows of every store are folded together as one store's would be.

    statement: what to find from fold's steps, if not the steps themselves (see view)
    """
    timeline_type, state_type, _ = timelines
    rows = [(at, *row) for at, of_store in enumerate(found) for row in of_store]
    if not rows:
        return []
    # name, event_id, number, entry time, action, path, parent, value
    places = {
        key: place
        for place, key in enumerate(
            sorted({(row[4], row[0], row[3], row[1]) for row in rows}), start=1
        )
    }
    table = pa.Table.from_pylist(
        [
            {
                "timeline_type": timeline_type,
                "state_type": state_type,
                "timeline_name": name,
                "event_id": event_id,
                "number": places[entry_time, at, number, name],
                "action": action,
                "path": path,
                "parent": parent,
                "value": value,
            }
            for at, name, event_id, number, entry_time, action, path, parent, value in rows
        ],
        _MERGED,
    )
    held = sa.table(
        "merged",
        *(
            sa.column(f.name, sa.BigInteger() if f.name == "number" else sa.Text())
            for f in _MERGED
        ),
    )
    sql, params = duckdb_sql(statement(fold(held, timelines, None)))
    with duckdb.connect() as conn:
        conn.register("merged", table)
        return [tuple(row) for row in conn.sql(sql, params=params).fetchall()]


def fold(
    table: sa.FromClause,
    timelines: Timelines,
    withdrawn: Withdrawn | None,
    *times: dt.datetime,
) -> sa.CompoundSelect:
    """The state of each timeline in one store, as of the times, as steps to make it by (see Step and states).

    withdrawn: which events do not count, or None if none of the rows' events were withdrawn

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
            *_standing(table, timelines, withdrawn, *times),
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
    # The first of the union, which names its columns
    set_ = sa.select(
        stands.c.timeline,
        stands.c.run,
        _text("set").label("action"),
        stands.c.path,
        stands.c.value,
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
