"""Views of Timelined objects: sums over the records which a state holds in a dict, grouped by some of their fields,
which the store works out from the rows of the events. See View."""

import datetime as dt
import json
from collections.abc import Callable, Sequence
from functools import partial, reduce
from typing import Any, get_args, get_origin, get_type_hints

import pyarrow as pa
import sqlalchemy as sa
from pydantic_core import to_json
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql import operators
from sqlalchemy.sql.expression import FunctionElement

from . import fold
from .arrow import typed_dict_fields
from .event import Json, path_key
from .events import (
    _STATE_TYPES,
    Timeline,
    Timelined,
    _folded,
    _heads,
    _layers,
    _resolved,
)
from .persistable_store import PersistableStore
from .query import FieldColumn, _Fields
from .reference import COLLECTOR, ReferenceCollector
from .type_registry import TypeRegistry
from .typed_cache import type_adapter


class _position(FunctionElement):
    """Where one string first occurs in another, counting from 1: 0 if it does not"""

    inherit_cache = True
    type = sa.Integer()


@compiles(_position)
def _strpos(element: Any, compiler: Any, **kw: Any) -> str:
    return f"strpos({compiler.process(element.clauses, **kw)})"


@compiles(_position, "sqlite")
def _instr(element: Any, compiler: Any, **kw: Any) -> str:
    return f"instr({compiler.process(element.clauses, **kw)})"


def _column(field: Any) -> FieldColumn:
    # A field which references objects is a stand-in for them until compared, so its query column is asked for
    column = field._column() if isinstance(field, _Fields) else field
    if not isinstance(column, FieldColumn):
        raise TypeError(f"{field!r} is not a field of a class, e.g. Leg.c.quantity")
    return column


class View:
    """A sum of one field of the records which a state holds in a dict, grouped by others of their fields. E.g. the
    positions of a deal, whose state holds its legs as legs: dict[str, Leg]:

        class Deal(Timelined[DealState]):
            positions = View(Leg.c.quantity, by=(Leg.c.instrument,))
            positions_by_book = View(Leg.c.quantity, by=(Leg.c.book_to, Leg.c.instrument))

    deal.positions(store) is one deal's, by instrument: {instrument: quantity}. Deal.positions(store) is that of every
    deal, and Deal.positions(store, where=Leg.c.book_to == book) that of the legs of one book only. Grouped by more
    than one field, the sums are nested, e.g. {book: {instrument: quantity}}. A view takes the same times as state().

    The store works out the sums from the rows of the events, so neither the events nor the states are read. A
    cancelled timeline counts for nothing. Timelines with an event that has a step of its own (see Event.apply) are
    worked out in Python, then summed.

    Each field grouped by, and the field compared in where, must be one of the record's own and hold one value: a
    Reference, which groups by the object referenced, or e.g. a str or a date. The field summed must hold a number.

    state: the state whose dict of records is summed, if more than one of the class's states holds such a dict
    """

    def __init__(self, measure: Any, by: Sequence[Any], state: type | None = None):
        self.__of = state
        self.__measure = _column(measure)
        self.__by = [_column(b) for b in by]
        roots = {c.roots for c in (self.__measure, *self.__by)}
        if len(roots) != 1 or len(self.__measure.roots) != 1:
            raise TypeError("A view sums and groups by fields of one class")
        self.__record: type = self.__measure.roots[0]
        self.__hints = get_type_hints(self.__record, include_extras=True)
        self.__check(self.__measure, "summed", number=True)
        for b in self.__by:
            self.__check(b, "grouped by")

    def __check(self, column: FieldColumn, what: str, number: bool = False) -> str:
        # The field's name, if it is one of the record's own which holds one value
        name, *deeper = column.path
        arrow_type = _STATE_TYPES.arrow_type(self.__hints[name])
        if deeper or pa.types.is_nested(arrow_type):
            raise TypeError(
                f"{column.name} cannot be {what}: it does not hold one value"
            )
        if number and not (
            pa.types.is_integer(arrow_type) or pa.types.is_floating(arrow_type)
        ):
            raise TypeError(f"{column.name} cannot be {what}: it is not a number")
        return name

    def __set_name__(self, owner: type[Timelined], name: str):
        # The state, and its field, which hold the records in a dict
        found = [
            (state, field)
            for state in owner.states()
            if self.__of in (None, state)
            for field, hint in (typed_dict_fields(state) or {}).items()
            if get_origin(hint) is dict and get_args(hint)[1] is self.__record
        ]
        if len(found) != 1:
            states = "it" if self.__of else "its states"
            raise TypeError(
                f"{owner.__name__}.{name}: {states} have {len(found)} dicts of {self.__record.__name__}, not one. "
                "Say which state, if several do"
            )
        ((self.__state, self.__field),) = found

    def __get__(self, subject: Any, owner: type) -> Callable[..., dict[Any, Any]]:
        if subject is None:
            return partial(self.__read, owner, None)
        return partial(self.__read, type(subject), [str(subject.name)])

    def __read(
        self,
        owner: type,
        names: list[str] | None,
        store: PersistableStore,
        where: Any = None,
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
    ) -> dict[Any, Any]:
        times = effective_time, entry_time
        compared = None if where is None else self.__compared(where)
        layers = list(reversed(list(_layers(store))))
        timeline_type = TypeRegistry().registered_name(owner)
        timelines: fold.Timelines = (timeline_type, self.__state.__name__, names)
        heads = _heads(layers, timelines, times)
        left_out = sorted(heads.cancelled | heads.replayed)

        def only(table: sa.FromClause) -> sa.FromClause:
            # Those worked out in Python, or not at all, are left out
            if not left_out:
                return table
            return (
                sa.select(table)
                .where(table.c.timeline_name.not_in(left_out))
                .subquery()
            )

        def statement(steps: sa.CompoundSelect) -> sa.Select:
            return self.__statement(steps.subquery("steps"), compared)

        if len(layers) == 1:
            found = layers[0]._events(
                lambda table: statement(
                    fold.fold(only(table), timelines, heads.gone[0], *times)
                ),
                timeline_type,
            )
        else:
            found = fold.merged(
                [
                    layer._events(
                        lambda table, at=at: fold.reduced(
                            only(table), timelines, heads.gone[at], *times
                        ),
                        timeline_type,
                    )
                    for at, layer in enumerate(layers)
                ],
                timelines,
                statement,
            )
        sums: dict[tuple, float] = {}
        for *keys, total in found:
            sums[tuple(keys)] = sums.get(tuple(keys), 0) + (total or 0)
        if python := sorted(heads.replayed - heads.cancelled):
            folded = _folded(
                store,
                [Timeline(timeline_type, n, self.__state.__name__) for n in python],
                *times,
            )
            for state, _ in folded.values():
                for keys, total in self.__summed(state, compared):
                    sums[keys] = sums.get(keys, 0) + total
        return self.__nested(store, sums, times)

    def __compared(self, where: Any) -> tuple[str, str]:
        # The field compared, and the value compared with, as JSON as events hold it
        if not (
            isinstance(where, sa.BinaryExpression)
            and where.operator is operators.eq
            and isinstance(where.left, FieldColumn)
            and where.left.roots == (self.__record,)
            and isinstance(where.right, sa.BindParameter)
        ):
            raise TypeError(
                f"where compares a field of {self.__record.__name__} with a value, e.g. Leg.c.book_to == book"
            )
        name = self.__check(where.left, "compared")
        held = type_adapter(self.__hints[name]).dump_python(
            where.right.value, mode="json", context={COLLECTOR: ReferenceCollector()}
        )
        return name, to_json(held).decode()

    def __statement(
        self, steps: sa.Subquery, compared: tuple[str, str] | None
    ) -> sa.Select:
        """The sums, each with what it is grouped by, from fold's steps. A value grouped by is as JSON"""
        s = steps.c
        prefix = path_key((self.__field,))
        # A path beneath the dict is the record's key, then the field's path within the record
        rest = sa.func.substr(s.path, len(prefix) + 1)
        slash = _position(rest, "/")
        leaves = (
            sa.select(
                s.timeline,
                sa.func.substr(rest, 1, slash - 1).label("record"),
                sa.func.substr(rest, slash + 1).label("field"),
                s.value,
            )
            # Not the dict itself, e.g. as {} when it holds no records
            .where(s.action == "set", fold._beneath(s.path, prefix), s.path != prefix)
            .cte("leaves")
        )
        lv = leaves.c

        def held(name: str, value: Any = lv.value) -> Any:
            return sa.func.max(sa.case((lv.field == path_key((name,)), value)))

        measure = held(self.__measure.path[0], sa.cast(lv.value, sa.Double()))
        records = sa.select(
            *(held(b.path[0]).label(f"by{i}") for i, b in enumerate(self.__by)),
            measure.label("measure"),
        ).group_by(lv.timeline, lv.record)
        if compared:
            records = records.having(held(compared[0]) == compared[1])
        r = records.cte("records").c
        keys = [r[f"by{i}"] for i in range(len(self.__by))]
        return sa.select(*keys, sa.func.sum(r.measure)).group_by(*keys)

    def __summed(
        self, state: Json, compared: tuple[str, str] | None
    ) -> list[tuple[tuple, float]]:
        """Each record of a state worked out in Python, as what it is grouped by and its measure, as __statement
        finds them"""

        def held(record: Json, name: str) -> str | None:
            value = record.get(name)
            return None if value is None else to_json(value).decode()

        return [
            (
                tuple(held(record, b.path[0]) for b in self.__by),
                record.get(self.__measure.path[0]) or 0,
            )
            for record in state.get(self.__field, {}).values()
            if not compared or held(record, compared[0]) == compared[1]
        ]

    def __nested(
        self,
        store: PersistableStore,
        sums: dict[tuple, float],
        times: tuple[dt.datetime, dt.datetime],
    ) -> dict[Any, Any]:
        # Each value grouped by made again from its JSON, as the state holding it is: a Reference becomes the object
        # it references, as of the same times
        made: list[dict[str | None, Any]] = []
        for at, b in enumerate(self.__by):
            held = sorted({keys[at] for keys in sums if keys[at] is not None})
            values = _resolved(
                store,
                list[self.__hints[b.path[0]]],
                [json.loads(h) for h in held],
                *times,
            )
            made.append({None: None, **dict(zip(held, values, strict=True))})
        nested: dict[Any, Any] = {}
        for keys, total in sums.items():
            *outer, last = (made[at][k] for at, k in enumerate(keys))
            reduce(lambda d, k: d.setdefault(k, {}), outer, nested)[last] = total
        return nested
