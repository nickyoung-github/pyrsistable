"""Queries of the objects in a store, as SQLAlchemy conditions on their fields: install pyrsistable[sql]

    db.exec(select(Trade).where(Trade.c.counterparty.parent.country == "Belgium", Trade.c.notional > 1e6))
    db.exec(select(Trade).where(lambda t: t.notional > 1e6))
    db.exec(select(Trade).order_by(col(Trade.c.notional).desc()).limit(10))

A class's attribute c is a stand-in for it, as columns gives, whose attributes are the query columns of its fields:
SQLAlchemy's, so with its operators. Those of a field holding an object, embedded or by Reference, are the object's fields: and of one which may
hold an object of any of several classes, a DiscriminatedUnion or a Reference to a union, the fields of them all.
"""

import datetime as dt
from collections.abc import Callable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from contextlib import suppress
from copy import copy
from dataclasses import dataclass
from functools import cache
from types import NoneType, UnionType
from typing import Annotated, Any, Self, Union, cast, get_args, get_origin

import pyarrow as pa
import sqlalchemy as sa
from orjson import dumps
from pydantic import ValidationError
from pydantic_addons import DiscriminatedMarker, tag
from pydantic_core import to_jsonable_python
from sqlalchemy.dialects.postgresql.base import PGDialect
from sqlalchemy.sql import operators, visitors
from sqlalchemy.sql.elements import Null
from sqlalchemy.types import NullType

from .arrow import (
    ArrowConverter,
    UnsupportedTypeError,
    dataclass_fields,
    pydantic_fields,
    typed_dict_fields,
)
from .persistable import Persistable
from .persistable_id import PersistableId
from .reference import _Reference
from .type_registry import TypeRegistry, UnregisteredTypeError
from .typed_cache import type_adapter


@cache
def _hints(typ: Any) -> Mapping[str, Any]:
    """The type hints of the fields of a struct-like type: none if it is not one"""
    if not isinstance(typ, type):
        return {}
    return dataclass_fields(typ) or pydantic_fields(typ) or typed_dict_fields(typ) or {}


class Member(str):
    """In the path of a field: the tag of the member of a DiscriminatedUnion which the rest of the path is within.
    The name of its field where a union is a struct of them, as in Parquet"""


@dataclass(frozen=True)
class _Held:
    """What a field holds, if objects: the struct-like types they may be of, and how they are held"""

    types: tuple[type, ...] = ()
    reference: bool = False
    # Of the members of a DiscriminatedUnion, each with its type
    tags: tuple[str, ...] | None = None


def _unwrapped(hint: Any) -> tuple[Any, tuple[Any, ...]]:
    """A hint without what annotates it, and without None if it may be: and what annotated it"""
    metadata: tuple[Any, ...] = ()
    while True:
        origin = get_origin(hint)
        members = [a for a in get_args(hint) if a is not NoneType]
        if origin is Annotated:
            hint, *extra = get_args(hint)
            metadata += tuple(extra)
        elif origin in (Union, UnionType) and len(members) == 1:
            hint = members[0]
        else:
            return hint, metadata


def _held(hint: Any) -> _Held:
    """What a field of hint holds: nothing, if not objects of struct-like types"""
    hint, metadata = _unwrapped(hint)
    members = (
        [a for a in get_args(hint) if a is not NoneType]
        if get_origin(hint) in (Union, UnionType)
        else [hint]
    )
    types = tuple(m for m in members if _hints(m))
    if any(isinstance(m, _Reference) for m in metadata):
        return _Held(types, reference=True)
    if any(isinstance(m, DiscriminatedMarker) for m in metadata):
        return _Held(types, tags=tuple(map(tag, types)))
    # Of one type, embedded: no other union is persisted
    return _Held(types if len(members) == 1 else ())


class _FieldType(NullType):
    """The type of a FieldColumn, and so of the values compared with it, until a store builds the query"""

    def __init__(self, column: "FieldColumn"):
        self.column = column

    def coerce_compared_value(self, op: Any, value: Any) -> Self:
        return self


class FieldColumn(sa.ColumnClause):
    """The field at path from roots, the classes selected: e.g. that of trade.counterparty.country"""

    inherit_cache = True

    def __init__(self, roots: tuple[type, ...], path: tuple[str, ...]):
        super().__init__(".".join(path), _FieldType(self))
        self.roots = roots
        self.path = path


class _Fields:
    """A stand-in for objects of any of types, at path from roots: its attributes are the query columns of their
    fields. Those referenced compare, by their ids"""

    def __init__(
        self,
        roots: tuple[type, ...],
        types: tuple[type, ...],
        path: tuple[str, ...] = (),
        reference: bool = False,
    ):
        self.__roots = roots
        self.__types = types
        self.__path = path
        self.__reference = reference

    def __repr__(self) -> str:
        names = " | ".join(t.__qualname__ for t in self.__roots)
        return ".".join((names, *self.__path))

    def __getattr__(self, name: str) -> Any:
        if self.__reference and not all(
            issubclass(t, Persistable) for t in self.__types
        ):
            raise TypeError(
                f"{self!r} is not stored, so has no fields to query: compare it with an object"
            )
        # Of those of its types which have the field
        held = [
            _held(h) for t in self.__types if (h := _hints(t).get(name)) is not None
        ]
        if not held:
            names = " | ".join(t.__qualname__ for t in self.__types)
            raise AttributeError(f"{names} has no field {name!r}")
        path = (*self.__path, name)
        if types := tuple(dict.fromkeys(t for h in held for t in h.types)):
            return _Fields(self.__roots, types, path, all(h.reference for h in held))
        return FieldColumn(self.__roots, path)

    def __column(self, compared: bool = True) -> FieldColumn:
        if not self.__path:
            raise TypeError(
                "Compare the fields of the objects selected, not the objects"
            )
        if compared and not self.__reference:
            names = " | ".join(t.__qualname__ for t in self.__types)
            raise TypeError(
                f"{'.'.join(self.__path)} is an embedded {names}: compare its fields"
            )
        return FieldColumn(self.__roots, self.__path)

    def _column(self) -> FieldColumn:
        # Within the package: the query column of a field which references objects (see view)
        return self.__column()

    def __eq__(self, other: object) -> Any:
        return self.__column() == other

    def __ne__(self, other: object) -> Any:
        return self.__column() != other

    def in_(self, others: Any) -> Any:
        return self.__column().in_(others)

    def is_(self, other: None) -> Any:
        return self.__column(compared=False).is_(other)

    def is_not(self, other: None) -> Any:
        return self.__column(compared=False).is_not(other)


def columns[T](*types: type[T]) -> type[T]:
    """A stand-in for a class, or for several: its attributes are the query columns of their fields, to compare in
    the conditions of a select of them. To type checkers it is the class, so they check the names of its fields"""
    return cast(Any, _Fields(types, types))


class Select[T: Persistable]:
    """The objects of types, registered Persistable classes, meeting all its conditions. They can be put in an
    order, and limited to some of them. See PersistableStore.exec"""

    def __init__(self, *types: type[T]):
        self.types = types
        self.conditions: tuple[sa.ColumnElement[bool], ...] = ()
        # Set by order_by, offset and limit
        self.ordering: tuple[sa.ColumnElement, ...] = ()
        self.skipped = 0
        self.at_most: int | None = None

    def __changed(self, **changes: Any) -> Self:
        """A copy with some attributes changed, so that a select can be built on without being altered"""
        made = copy(self)
        vars(made).update(changes)
        return made

    def where(
        self, *conditions: "sa.ColumnElement[bool] | bool | Callable[[type[T]], Any]"
    ) -> Self:
        """conditions: on the fields of a stand-in for the types, from columns: e.g. t.notional > 1e6. Or a function
        given one, which returns a condition. To type checkers, which take the stand-in's fields to be of their types,
        they are bools: see col"""
        made = []
        for condition in conditions:
            if not isinstance(condition, sa.ColumnElement) and callable(condition):
                condition = condition(columns(*self.types))
            if not isinstance(condition, sa.ColumnElement):
                # E.g. a bool, of a class's own attribute for a field, which is its default
                raise TypeError(
                    f"Not a condition on the fields of a stand-in from columns: {condition!r}"
                )
            made.append(condition)
        return self.__changed(conditions=(*self.conditions, *made))

    def order_by(self, *fields: Any) -> Self:
        """Puts the objects in order of fields of a stand-in for the types, e.g. t.notional. A field is ascending
        unless given as col(t.notional).desc(). Objects with the same value of one field are ordered by the next,
        and finally by their ids, so the order is the same every time. A function can be given instead: it is passed
        a stand-in and returns a field, or a tuple of them.

        An object whose field is None comes last, unless the field is given with .nulls_first()"""
        made = []
        for given in fields:
            if not isinstance(given, sa.ColumnElement) and callable(given):
                given = given(columns(*self.types))
            for field in given if isinstance(given, tuple) else [given]:
                if not isinstance(field, sa.ColumnElement):
                    # E.g. an embedded or referenced object: order by one of its fields instead
                    raise TypeError(
                        f"Not a field of a stand-in from columns, to order by: {field!r}"
                    )
                made.append(field)
        return self.__changed(ordering=(*self.ordering, *made))

    def limit(self, at_most: int | None) -> Self:
        """Gives at most this many objects: the first ones in the order asked for, or in order of id if no order
        was asked for. None removes the limit"""
        return self.__changed(at_most=_number_of_objects(at_most))

    def offset(self, skipped: int) -> Self:
        """Leaves out this many objects from the start, in the same order as limit uses"""
        return self.__changed(skipped=_number_of_objects(skipped))


def _number_of_objects[N: int | None](number: N) -> N:
    if number is not None and (not isinstance(number, int) or number < 0):
        raise ValueError(f"Not a number of objects: {number!r}")
    return number


select = Select


def col[T](field: T) -> sa.ColumnElement[T]:
    """A stand-in's field, as type checkers should take it to be, e.g. col(party.country).in_(["USA", "UK"])"""
    return cast(Any, field)


class ComparedAsJson(sa.JSON):
    """The type of a field which duckdb compares as the JSON it is held as. A value compared with it is given as the
    text of its JSON, which duckdb reads as JSON too"""

    cache_ok = True

    def bind_expression(self, bindvalue: Any) -> Any:
        return sa.func.json(bindvalue)


# How a field with no Arrow type, which a store holds as JSON if it holds it at all, may be compared: whole
_WHOLE = (
    operators.eq,
    operators.ne,
    operators.in_op,
    operators.not_in_op,
    operators.is_,
    operators.is_not,
)


def as_json_holds(value: Any) -> Any:
    """A value as a store holds it in JSON, and as it is compared with what is held. The items of a set are put in a
    fixed order, as a set has none of its own: so that equal sets are the same JSON"""
    if isinstance(value, AbstractSet):
        return sorted(map(as_json_holds, value), key=dumps)
    if isinstance(value, Mapping):
        # Its keys as pydantic makes them, which is not as it makes other values
        keys = to_jsonable_python(dict.fromkeys(value), bytes_mode="base64")
        return dict(zip(keys, map(as_json_holds, value.values()), strict=True))
    if isinstance(value, list | tuple):
        return [as_json_holds(item) for item in value]
    return to_jsonable_python(value, bytes_mode="base64")


def _registered(types: tuple[type, ...]) -> Iterator[str]:
    """The names the types are registered under, leaving out any that are not registered"""
    for typ in types:
        with suppress(UnregisteredTypeError):
            yield TypeRegistry().registered_name(typ)


def _referred(name: str, types: tuple[type, ...], value: Any) -> str:
    """The id of the object which the reference field name, to types, is compared with. It may be given as the object,
    its id or its id's text. Raises TypeError if it is none of those, or of a type the field does not refer to"""
    try:
        if isinstance(value, str):
            object_id = PersistableId.parse(value)
        else:
            # An id, or what has one: a Persistable or another Referent
            object_id = value if isinstance(value, PersistableId) else value.object_id
        typ = object_id.typ
    except (AttributeError, UnregisteredTypeError):
        raise TypeError(
            f"Cannot compare {value!r} with {name}: it is neither an object nor an object's id"
        ) from None
    # By name as well: a class which has been redefined, as in a notebook, is no subclass of the one it replaced
    if not issubclass(typ, types) and object_id.registered_name not in _registered(
        types
    ):
        names = " | ".join(t.__qualname__ for t in types)
        raise TypeError(f"Cannot compare {object_id} with {name}: it refers to {names}")
    return str(object_id)


def _value(
    arrow: ArrowConverter, name: str, hint: Any, value: Any, as_json: bool
) -> Any:
    """A value compared with the field name, of hint, as the field is persisted: as_json, if its column holds JSON.
    Raises TypeError if it is not of the field's type, nor what pydantic makes one of from"""
    if value is None or hint is None:
        # Or the field is of none of the types selected, so is null
        return None
    held = _held(hint)
    if held.reference:
        return _referred(name, held.types, value)
    if held.types:
        names = " | ".join(t.__qualname__ for t in held.types)
        raise TypeError(
            f"Cannot compare {value!r} with an embedded {names}: compare its fields"
        )
    # Of the field's type, as pydantic validates one: not of what constrains it, which what it is compared with need
    # not meet. Else each store would find nothing, or fail, as its database does
    try:
        value = type_adapter(_unwrapped(hint)[0]).validate_python(value)
    except ValidationError as e:
        raise TypeError(
            f"Cannot compare {value!r} with {name}: {e.errors()[0]['msg']}"
        ) from None
    if as_json:
        # As SQLStore writes what it holds as JSON: not as Arrow has it, which a tuple of given items is a struct in
        return as_json_holds(value)
    return arrow.arrow_value(value, arrow.arrow_type(hint))


# SQLAlchemy wraps a field in one of these for each of asc(), desc(), nulls_first() and nulls_last()
_NULLS_PLACED = (operators.nulls_first_op, operators.nulls_last_op)
_DIRECTIONS = (operators.asc_op, operators.desc_op, *_NULLS_PLACED)


def build(
    statement: Select,
    records: Callable[[type], sa.FromClause | None],
    field: Callable[[sa.FromClause, type, tuple[str, ...], Any], sa.ColumnElement],
    arrow: ArrowConverter,
    effective_time: dt.datetime,
    entry_time: dt.datetime,
    latest_versions: sa.FromClause | None = None,
) -> sa.Select | None:
    """A query of the ids of the objects which statement selects. An object is selected if it is not deleted and
    its latest version, as of the times, meets the conditions, as do those of the objects it references. The ids are
    in the statement's order and within its limit, if it has them. None if no objects of its types are persisted.

    records: the persisted records of a type, with columns _object_id, _effective_time and _entry_time, and _active
        unless every record was written before records had it: None if none
    field: a column of the latest of those records, given them, their type, a path within it (of a field of it, or of
        an object embedded in it, with a Member for each DiscriminatedUnion it is within) and the field's type hint:
        null if not persisted
    arrow: converts the values compared with fields, as when written
    latest_versions: a table of the _object_id of each object and the _entry_time of its latest version, given by a
        store which keeps one and whose records are indexed by those two columns. The latest version of each object
        is then looked up, which takes time in proportion to the records the conditions match. Without it, every
        record is ranked, which takes time in proportion to all of the records
    """
    # Each thing to order by is split into the key (a field, or something computed from fields) and its directions
    keys: list[sa.ColumnElement] = []
    directions: list[list[Any]] = []
    for key in statement.ordering:
        wrapped_in = []
        while isinstance(key, sa.UnaryExpression) and key.modifier in _DIRECTIONS:
            wrapped_in.append(key.modifier)
            key = key.element
        keys.append(key)
        directions.append(wrapped_in)

    built = [
        of_type
        for typ in statement.types
        if (of_type := _build(typ, statement.conditions, keys, records, field, arrow, effective_time, entry_time, latest_versions))
    ]  # fmt: skip
    ordered = bool(keys) or statement.skipped or statement.at_most is not None
    if not built:
        return None
    if len(built) == 1 and not ordered:
        return built[0][0]

    for i, key in enumerate(keys):
        if len({key_types[i] for _, _, key_types in built} - {None}) > 1:
            raise TypeError(
                f"{key} is of another type in each of the classes selected, so cannot be ordered by"
            )

    def typed(i: int, key: sa.ColumnElement) -> sa.ColumnElement:
        """A key which is null because the class has no such field, cast to the key's type in a class which has it.
        Otherwise PostgreSQL guesses that the nulls of two such classes are text, then refuses to combine them with
        a number"""
        if isinstance(key, Null):
            others = (of_type[1][i].type for of_type in built)
            if known := [t for t in others if not isinstance(t, NullType)]:
                return sa.cast(key, known[0])
        return key

    selects = [
        query.add_columns(*(typed(i, k).label(f"_k{i}") for i, k in enumerate(made)))
        for query, made, _ in built
    ]
    # The ids of every class together, so that the order and the limit apply to them all at once
    rows = (sa.union_all(*selects) if len(selects) > 1 else selects[0]).subquery()
    query = sa.select(rows.c._object_id)
    if not ordered:
        return query
    orders = []
    for i, wrapped_in in enumerate(directions):
        column = rows.c[f"_k{i}"]
        for direction in reversed(wrapped_in):
            column = direction(column)
        # Databases differ on where nulls go, so they go last unless the query says
        placed = set(wrapped_in) & set(_NULLS_PLACED)
        orders.append(column if placed else column.nulls_last())
    # Finally by id, so that the order is the same every time: paging with limit and offset relies on that
    return (
        query.order_by(*orders, rows.c._object_id)
        .limit(statement.at_most)
        .offset(statement.skipped or None)
    )


def _build(
    typ: type[Persistable],
    conditions: tuple[sa.ColumnElement[bool], ...],
    keys: list[sa.ColumnElement],
    records: Callable[[type], sa.FromClause | None],
    field: Callable[[sa.FromClause, type, tuple[str, ...], Any], sa.ColumnElement],
    arrow: ArrowConverter,
    effective_time: dt.datetime,
    entry_time: dt.datetime,
    latest_versions: sa.FromClause | None,
) -> tuple[sa.Select, list[sa.ColumnElement], list[str | None]] | None:
    """The query build makes, for the objects of one type and in no order. With it come the keys to order by, as
    columns of this type's records, and the Arrow type of each key that is a field. None if no objects of typ are
    persisted"""

    def latest(typ: type) -> sa.Subquery | None:
        if (persisted := records(typ)) is None:
            return None

        def as_of(versions: sa.FromClause) -> list[sa.ColumnElement[bool]]:
            """The conditions which keep only the versions as of the times. A time of max needs no condition, and
            being naive could not be compared with the times persisted anyway"""
            times = (
                (versions.c._effective_time, effective_time),
                (versions.c._entry_time, entry_time),
            )
            return [column <= time for column, time in times if time != dt.datetime.max]

        c, bounds = persisted.c, as_of(persisted)
        if latest_versions is None:
            rank = sa.func.row_number().over(
                partition_by=c._object_id, order_by=c._entry_time.desc()
            )
            ranked = sa.select(persisted, rank.label("_rank")).where(*bounds).subquery()
            return sa.select(ranked).where(ranked.c._rank == 1).subquery()
        if not bounds:
            # As of now: the version which the table of latest versions names
            named = latest_versions.c
            is_latest = sa.exists().where(
                named._object_id == c._object_id, named._entry_time == c._entry_time
            )
        else:
            # As of an earlier time: the version which no other version, as of that time, was written after
            later = persisted.alias()
            is_latest = ~sa.exists().where(
                later.c._object_id == c._object_id,
                later.c._entry_time > c._entry_time,
                *as_of(later),
            )
        return sa.select(persisted).where(*bounds, is_latest).subquery()

    if (root := latest(typ)) is None:
        return None

    def arrow_type(hint: Any) -> Any:
        """A field's Arrow type: None if it has none, so is held as JSON by any store which holds it"""
        try:
            return arrow.arrow_type(hint)
        except UnsupportedTypeError:
            return None

    source: sa.FromClause = root
    # The latest records of the objects referenced, by the steps to the reference: None if none are persisted
    referenced: dict[tuple[Any, ...], sa.Subquery | None] = {}
    resolved: dict[tuple[str, ...], tuple[sa.ColumnElement, Any]] = {}

    def resolve(column: FieldColumn) -> tuple[sa.ColumnElement, Any]:
        """A field's column, and its type hint"""
        nonlocal source
        if typ not in column.roots:
            names = " | ".join(t.__qualname__ for t in column.roots)
            raise TypeError(
                f"{names}.{column.name} is not a field of {typ.__qualname__}"
            )
        if (path := column.path) not in resolved:
            # Where the path so far may lead, as a field may hold an object of any of several types: the steps taken,
            # the latest records it is within, their type, the type of the object reached, and its path within them
            ways: list[
                tuple[
                    tuple[Any, ...], sa.FromClause | None, type, type, tuple[str, ...]
                ]
            ]
            ways = [((), root, typ, typ, ())]
            found: list[tuple[sa.ColumnElement, Any]] = []
            for i, name in enumerate(path):
                onward: list[Any] = []
                for steps, latest_records, owner, reached, local in ways:
                    if (hint := _hints(reached).get(name)) is None:
                        continue  # Not a field of this type
                    local = (*local, name)
                    held = _held(hint)
                    if i == len(path) - 1:
                        # Null if none of the type it is within are persisted
                        found.append(
                            (
                                sa.null()
                                if latest_records is None
                                else field(latest_records, owner, local, hint),
                                hint,
                            )
                        )
                    elif held.reference:
                        for member in held.types:
                            # A left join per reference followed. A latest version per id, so it adds no rows
                            if (key := (*steps, name, member)) not in referenced:
                                joined = referenced[key] = (
                                    None if latest_records is None else latest(member)
                                )
                                if latest_records is not None and joined is not None:
                                    source = source.outerjoin(
                                        joined,
                                        field(latest_records, owner, local, hint)
                                        == joined.c._object_id,
                                    )
                            onward.append((key, referenced[key], member, member, ()))
                    else:
                        for index, member in enumerate(held.types):
                            within = (
                                local
                                if held.tags is None
                                else (*local, Member(held.tags[index]))
                            )
                            onward.append(
                                (
                                    (*steps, name, member),
                                    latest_records,
                                    owner,
                                    member,
                                    within,
                                )
                            )
                ways = onward
            if len({str(arrow_type(hint) or hint) for _, hint in found}) > 1:
                raise TypeError(
                    f"{column.name} is of another type in each of the classes it may be a field of"
                )
            # Of whichever its object is of: the others are null
            resolved[path] = (
                (
                    sa.func.coalesce(*(c for c, _ in found))
                    if len(found) > 1
                    else found[0][0],
                    found[0][1],
                )
                if found
                else (sa.null(), None)
            )
        return resolved[path]

    def replace(element: Any, **_: Any) -> Any:
        if isinstance(element, sa.BinaryExpression) and element.operator not in _WHOLE:
            for side in (element.left, element.right):
                if isinstance(side, FieldColumn):
                    hint = resolve(side)[1]
                    if hint is not None and arrow_type(hint) is None:
                        raise UnsupportedTypeError(
                            f"{side.name} can only be compared for being equal, one of, or None: it is held as "
                            f"JSON, as {hint} has no Arrow type"
                        )
        if (
            isinstance(element, sa.BinaryExpression)
            and isinstance(right := element.right, sa.BindParameter)
            and right.expanding
            and not right.value
        ):
            # In no values, which a database may be unable to type
            return sa.true() if element.operator is operators.not_in_op else sa.false()
        if isinstance(element, FieldColumn):
            return resolve(element)[0]
        if isinstance(element, sa.BindParameter) and isinstance(
            element.type, _FieldType
        ):
            # A value compared with a field: converted, and of the field's type
            column, hint = resolve(element.type.column)
            value: Any = element.value
            as_json = isinstance(column.type, sa.JSON)
            name = element.type.column.name

            def compared(value: Any) -> Any:
                value = _value(arrow, name, hint, value, as_json)
                if isinstance(column.type, ComparedAsJson):
                    return dumps(value).decode()
                return value

            return sa.bindparam(
                None,
                [compared(v) for v in value] if element.expanding else compared(value),
                type_=column.type,
                expanding=element.expanding,
                unique=True,
            )
        return None

    made = [visitors.replacement_traverse(c, {}, replace) for c in conditions]
    if (active := root.c.get("_active")) is not None:
        # Not deleted. A record written before records had _active has null, and is not deleted
        made.insert(0, sa.func.coalesce(active, sa.true()))

    key_types: list[str | None] = []
    for key in keys:
        hint = resolve(key)[1] if isinstance(key, FieldColumn) else None
        key_type = None if hint is None else arrow_type(hint)
        if hint is not None and (key_type is None or pa.types.is_nested(key_type)):
            # A collection, or a field a store holds as JSON, which databases order differently if at all
            raise UnsupportedTypeError(
                f"{key.name} cannot be ordered by: {hint} is not a single value"
            )
        key_types.append(key_type and str(key_type))
    ordered = [visitors.replacement_traverse(k, {}, replace) for k in keys]
    return (
        sa.select(root.c._object_id).select_from(source).where(*made),
        ordered,
        key_types,
    )


_DUCKDB = PGDialect(paramstyle="qmark")


def duckdb_sql(query: sa.Select | sa.CompoundSelect) -> tuple[str, list[Any]]:
    """query as duckdb's SQL, whose dialect is PostgreSQL's, and its parameters"""
    compiled = query.compile(
        dialect=_DUCKDB, compile_kwargs={"render_postcompile": True}
    )
    # Read once: SQLAlchemy makes the dict again each time, which for many parameters is slow
    params = compiled.params
    return str(compiled), [params[k] for k in compiled.positiontup or ()]
