"""What a viewer may ask of a store, and the shapes of the answers.

A viewer shows the objects in a store as tables, one per type. It lets a person look at the history of an object and
follow its references to other objects. Explorer is everything a viewer needs for that. StoreExplorer (in
explorer) answers from a store. A viewer written in Python calls a Explorer directly. Any other viewer calls it
through the web service (in explorer_service), which exposes each method as a request:

    types()                        GET  /api/types
    schema(type_name)              GET  /api/types/{type_name}
    objects(type_name, query)      POST /api/types/{type_name}/objects   (the query is the request's body)
    read(object_id, as_of)         GET  /api/object?id={object_id}
    history(object_id)             GET  /api/object/history?id={object_id}
    timeline(object_id, of, as_of) GET  /api/object/timeline?id={object_id}&of={of}

An object id is passed as a parameter, not as part of the path, because it contains a "/". The times of an as_of are
passed as the parameters effective_time and entry_time.

The shapes are plain data, so the web service can describe them (as OpenAPI) and a TypeScript viewer's types can be
generated from that description.

The viewer never needs the Python classes of the objects. Everything is described in terms of types, columns, rows
and object ids, and every value is in JSON form:

    datetime, date, time    ISO 8601 text, a datetime with its zone: "2022-09-19T09:00:00Z"
    Decimal                 text, to keep its precision: "98.50"
    bytes                   base64 text
    Enum                    its value
    UUID                    text
    a reference             the object id of the object referred to, as text: "Customer/5f0c..."
    a list, set or tuple    an array
    a struct                an object with a key for each field
    a map                   an object, with each key as it is written in JSON: a date key is "2022-09-19"
    nothing                 null
"""

import datetime as dt
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from pydantic import JsonValue


@dataclass(frozen=True, kw_only=True)
class AsOf:
    """The times to read as of, to see the store as it was in the past. They mean the same as when reading from a
    store, except that the latest is None rather than datetime.max, which JSON cannot hold."""

    effective_time: dt.datetime | None = None
    """Leave out what takes effect after this time. None for no limit."""
    entry_time: dt.datetime | None = None
    """Leave out what was written after this time. None for no limit."""


LATEST = AsOf()


class Kind(StrEnum):
    """What a value is, so that a viewer knows how to show it, sort it and filter on it."""

    TEXT = "text"
    INTEGER = "integer"
    NUMBER = "number"
    DECIMAL = "decimal"
    BOOLEAN = "boolean"
    DATE = "date"
    TIME = "time"
    DATETIME = "datetime"
    BYTES = "bytes"
    REFERENCE = "reference"
    LIST = "list"
    MAP = "map"
    STRUCT = "struct"
    OTHER = "other"
    """Anything else, e.g. a DiscriminatedUnion: to be shown as the JSON it is sent as"""


@dataclass(frozen=True, kw_only=True)
class ValueType:
    """The type of a value. It describes itself all the way down, so a viewer can find the references inside a list
    or a struct as well as those in a column of their own."""

    kind: Kind
    optional: bool = False
    """Whether the value may be null"""
    refers_to: tuple[str, ...] = ()
    """For a reference: the names of the types it may refer to"""
    fields: tuple["Column", ...] = ()
    """For a struct: its fields"""
    items: "ValueType | None" = None
    """For a list: the type of its items. For a map: the type of its values"""
    keys: "ValueType | None" = None
    """For a map: the type of its keys"""


@dataclass(frozen=True, kw_only=True)
class Column:
    """One column of a type's table, or one field of a struct."""

    name: str
    type: ValueType
    identifies: bool = False
    """Whether it is one of the fields that identify the object (its id fields)"""
    state: bool = False
    """Whether it holds one of the states of a Timelined object. Such a column is a struct, named after the state,
    and its value is worked out from the events of the object's timeline."""
    queryable: bool = True
    """Whether a query may filter and sort on it"""


@dataclass(frozen=True, kw_only=True)
class TypeSummary:
    """One type in the store, as listed by Explorer.types."""

    name: str
    """The name the type is registered under, which is also the first part of its objects' ids"""
    states: tuple[str, ...] = ()
    """For a Timelined type: the names of its states"""


@dataclass(frozen=True, kw_only=True)
class TypeSchema(TypeSummary):
    """A type and the columns of its table."""

    columns: tuple[Column, ...]


class Op(StrEnum):
    EQUALS = "equals"
    NOT_EQUALS = "not_equals"
    LESS = "less"
    LESS_OR_EQUAL = "less_or_equal"
    GREATER = "greater"
    GREATER_OR_EQUAL = "greater_or_equal"
    ONE_OF = "one_of"
    CONTAINS = "contains"
    IS_NULL = "is_null"


@dataclass(frozen=True, kw_only=True)
class Filter:
    """A condition that an object must meet to be in the results."""

    path: tuple[str, ...]
    """The column's name, followed by the keys leading to a value inside it if it is a struct: ("terms", "price")"""
    op: Op
    value: JsonValue = None
    """What to compare with. A list for ONE_OF, text for CONTAINS, and not used by IS_NULL."""


@dataclass(frozen=True, kw_only=True)
class Sort:
    path: tuple[str, ...]
    """As Filter.path"""
    descending: bool = False


@dataclass(frozen=True, kw_only=True)
class Query:
    """Which objects of a type to return, and in what order. The filtering, sorting and paging are done by the
    Explorer, so a viewer only ever holds the rows it is showing."""

    filters: tuple[Filter, ...] = ()
    """An object must meet all of them"""
    sort: tuple[Sort, ...] = ()
    """The first decides the order, and each of the others breaks ties in the one before it"""
    offset: int = 0
    """How many objects to skip"""
    limit: int = 100
    """The most objects to return"""
    deleted: bool = False
    """Whether to include objects that have been deleted"""
    as_of: AsOf = LATEST
    """To read a later page of the same results, pass the as_of of the first Page. The store may have changed in
    between, and this keeps the pages consistent with each other."""


@dataclass(frozen=True, kw_only=True)
class Version:
    """One version of an object: when it was written, who wrote it, and from when it applies."""

    entry_time: dt.datetime
    effective_time: dt.datetime
    user: str
    host: str
    deleted: bool = False
    """Whether this version records that the object was deleted"""


@dataclass(frozen=True, kw_only=True)
class Row:
    """One object, as a row of its type's table: the version of it that is current as of the times asked for."""

    object_id: str
    version: Version
    values: dict[str, JsonValue]
    """The value in each column, by the column's name"""


@dataclass(frozen=True, kw_only=True)
class Page:
    """Some of the objects of a type that a Query found."""

    rows: tuple[Row, ...]
    total: int
    """How many objects the query found in all, of which these rows are some"""
    as_of: AsOf
    """The times the page was read as of, with the entry time always filled in: see Query.as_of"""


@dataclass(frozen=True, kw_only=True)
class StoredObject(Row):
    """One object on its own, which is what a viewer shows when a reference is followed."""

    type_name: str
    timelines: tuple[str, ...] = ()
    """For a Timelined object: the names of its states, each to be read with Explorer.timeline"""


@dataclass(frozen=True, kw_only=True)
class Change(Row):
    """One version in the history of an object, with what it changed."""

    changed: tuple[str, ...] = ()
    """The names of the columns whose values differ from the version before. Empty for the first version."""


class EventKind(StrEnum):
    CREATED = "created"
    AMENDED = "amended"
    REMOVED = "removed"
    DELETED = "deleted"
    CANCELLED = "cancelled"
    CUSTOM = "custom"
    """An event of a class of the user's own, which is none of the others nor made from one"""


@dataclass(frozen=True, kw_only=True)
class TimelineEvent:
    """One event in a timeline. See pyrsistable.events."""

    object_id: str
    number: int
    kind: EventKind
    version: Version
    """When the event was written, who wrote it, and from when it takes effect"""
    provisional: bool = False
    active: bool = True
    """Whether it counts towards the state. It does not if it has been deleted, or is provisional and has given
    way."""
    state: JsonValue = None
    """For CREATED and AMENDED: the state, or the part of it, that the event gave"""
    paths: tuple[tuple[str, ...], ...] = ()
    """For REMOVED: the path to each value removed"""
    deletes: str | None = None
    """For DELETED: the object id of the event it deletes"""


@dataclass(frozen=True, kw_only=True)
class Timeline:
    """One state of a Timelined object, and the events it was worked out from."""

    object_id: str
    of: str
    """The name of the state"""
    state: JsonValue
    cancelled: bool
    events: tuple[TimelineEvent, ...]
    """Every event, in the order they are applied"""


class Explorer(Protocol):
    """Everything a viewer may ask of one store. Each method stands alone: nothing is remembered between calls.

    A type or an object that the store does not have raises a LookupError (over the web, a 404).
    """

    def types(self) -> tuple[TypeSummary, ...]:
        """The types the store has objects of, in order of name"""
        ...

    def schema(self, type_name: str) -> TypeSchema:
        """A type and the columns of its table"""
        ...

    def objects(self, type_name: str, query: Query = Query()) -> Page:
        """A page of the objects of a type, each as it currently is. Deleted objects are left out unless asked for"""
        ...

    def read(self, object_id: str, as_of: AsOf = LATEST) -> StoredObject:
        """One object, e.g. the one a reference refers to"""
        ...

    def history(self, object_id: str) -> tuple[Change, ...]:
        """Every version of an object, newest first, including those that deleted it"""
        ...

    def timeline(self, object_id: str, of: str, as_of: AsOf = LATEST) -> Timeline:
        """One state of a Timelined object and its events"""
        ...
