"""Arrow types for python type hints, e.g. for writing Parquet. Standalone: depends only on pyarrow and pydantic.

ArrowConverter handles python's scalar, container, Enum, Literal and Optional types, dataclasses, pydantic models and
TypedDicts.
Where dataclass-native has a type too, it is as its ARROW_FORMAT.md has it, but for an Enum, a UUID and the digits of
a Decimal: a tuple of given items is a struct of a field for each, named by its position, and a set and a dict's keys
are in ascending order.
Extend it with:
- add_type: a type (and its subclasses) as a given arrow type, with a conversion for values pyarrow does not accept
- add_struct: a function returning the fields of struct-like types, e.g. attrs classes or msgspec Structs
- add_handler: a function from any type hint and its Annotated metadata to an arrow type

Those added most recently take precedence, including over the built-in handling.
"""

import datetime as dt
from collections.abc import Callable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import fields, is_dataclass
from decimal import Decimal
from enum import Enum
from itertools import pairwise
from types import NoneType, UnionType
from typing import (
    Annotated,
    Any,
    Literal,
    NotRequired,
    ReadOnly,
    Required,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)
from uuid import UUID

import pyarrow as pa
from pydantic import AwareDatetime, BaseModel, NaiveDatetime
from pydantic_addons import frozendict

# (converter, hint, Annotated metadata) -> arrow type, or None if not handled
type TypeHandler = Callable[[ArrowConverter, Any, tuple[Any, ...]], pa.DataType | None]

# type -> {field name: type hint}, or None if not handled
type StructFields = Callable[[type], Mapping[str, Any] | None]

# When not constrained by max_digits/decimal_places
_DECIMAL_PRECISION, _DECIMAL_SCALE = 38, 18


class UnsupportedTypeError(TypeError):
    """A type with no arrow equivalent"""


def dataclass_fields(typ: type) -> Mapping[str, Any] | None:
    if not is_dataclass(typ):
        return None

    hints = get_type_hints(typ, include_extras=True)  # Keeping Annotated metadata
    return {f.name: hints[f.name] for f in fields(typ)}


def pydantic_fields(typ: type) -> Mapping[str, Any] | None:
    if not issubclass(typ, BaseModel):
        return None

    # pydantic moves Annotated metadata to FieldInfo.metadata
    return {
        name: Annotated[f.annotation, *f.metadata] if f.metadata else f.annotation
        for name, f in typ.model_fields.items()
    }


def typed_dict_fields(typ: type) -> Mapping[str, Any] | None:
    if not is_typeddict(typ):
        return None

    # Strip Required/NotRequired/ReadOnly: they do not change how a key is stored. A missing key is stored as null
    return {
        name: get_args(hint)[0]
        if get_origin(hint) in (Required, NotRequired, ReadOnly)
        else hint
        for name, hint in get_type_hints(typ, include_extras=True).items()
    }


def _differences(
    arrow_type: pa.DataType, file_type: pa.DataType, path: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], str | None]]:
    # (path, type change) of the fields removed (None), or whose types have changed. Added fields are compatible: their
    # defaults apply on reading
    if arrow_type == file_type:
        return
    if pa.types.is_struct(arrow_type) and pa.types.is_struct(file_type):
        fields = {f.name: f.type for f in arrow_type}
        for f in file_type:
            if f.name in fields:
                yield from _differences(fields[f.name], f.type, (*path, f.name))
            else:
                yield (*path, f.name), None
    elif pa.types.is_map(arrow_type) and pa.types.is_map(file_type):
        yield from _differences(arrow_type.key_type, file_type.key_type, (*path, "key"))
        yield from _differences(
            arrow_type.item_type, file_type.item_type, (*path, "value")
        )
    elif pa.types.is_list(arrow_type) and pa.types.is_list(file_type):
        yield from _differences(
            arrow_type.value_type, file_type.value_type, (*path, "item")
        )
    else:
        yield path, f"{arrow_type}, but {file_type} when persisted"


class ArrowConverter:
    def __init__(self):
        self.__handlers: list[TypeHandler] = []
        self.__structs: list[StructFields] = [
            pydantic_fields,
            dataclass_fields,
            typed_dict_fields,
        ]
        # Checked in order, so subclasses precede their bases. A plain datetime is stored as UTC, keeping the instant:
        # it must be aware (see arrow_value). Use pydantic's NaiveDatetime for no time zone
        self.__types: dict[type, tuple[pa.DataType, Callable[[Any], Any] | None]] = {  # pyright: ignore[reportAttributeAccessIssue]
            NaiveDatetime: (pa.timestamp("us"), None),
            AwareDatetime: (pa.timestamp("us", tz="UTC"), None),
            bool: (pa.bool_(), None),
            int: (pa.int64(), None),
            float: (pa.float64(), None),
            str: (pa.string(), None),
            bytes: (pa.binary(), None),
            dt.datetime: (pa.timestamp("us", tz="UTC"), None),
            dt.date: (pa.date32(), None),
            dt.time: (pa.time64("us"), None),
            dt.timedelta: (pa.duration("us"), None),
            # Not pa.uuid(): pyarrow cannot convert python values to extension types nested in a struct
            UUID: (pa.string(), str),
        }
        self.__schemas: dict[type, pa.Schema] = {}
        self.__to_arrow: dict[type, Callable[[Any], Any] | None] = {}
        self.__converters: dict[pa.DataType, Callable[[Any], Any]] = {}

    def add_type(
        self,
        typ: type,
        arrow_type: pa.DataType,
        to_arrow: Callable[[Any], Any] | None = None,
    ):
        """Store typ, and its subclasses, as arrow_type. to_arrow converts values which pyarrow does not accept"""
        self.__types.pop(typ, None)  # So that typ moves to the front
        self.__types = {typ: (arrow_type, to_arrow), **self.__types}
        self.__changed()

    def add_struct(self, struct_fields: StructFields):
        """struct_fields returns the field type hints of the struct-like types it handles, else None"""
        self.__structs.insert(0, struct_fields)
        self.__changed()

    def add_handler(self, handler: TypeHandler):
        """handler returns the arrow type for the type hints, with their Annotated metadata, it handles, else None"""
        self.__handlers.insert(0, handler)
        self.__changed()

    def arrow_schema(self, typ: type) -> pa.Schema:
        """The schema of a struct-like type, e.g. a dataclass or pydantic model"""
        if (schema := self.__schemas.get(typ)) is None:
            if (hints := self.struct_fields(typ)) is None:
                raise UnsupportedTypeError(f"Not a struct-like type: {typ}")
            schema = self.__schemas[typ] = pa.schema(self.__arrow_fields(hints))
        return schema

    def arrow_type(self, hint: Any, metadata: tuple[Any, ...] = ()) -> pa.DataType:
        origin, args = get_origin(hint), get_args(hint)

        if origin is Annotated:
            return self.arrow_type(args[0], (*metadata, *args[1:]))

        for handler in self.__handlers:
            if (arrow_type := handler(self, hint, metadata)) is not None:
                return arrow_type

        if origin is Union or origin is UnionType:
            if len(members := [a for a in args if a is not NoneType]) == 1:
                return self.arrow_type(members[0], metadata)
            raise UnsupportedTypeError(
                f"Unsupported union {hint}: only T | None is supported"
            )

        if origin is Literal:
            return self.__value_type(args, hint)

        if origin is tuple and args and Ellipsis not in args:
            # Of given items, which may differ in type: a field for each, named by its position
            return pa.struct([(str(i), self.arrow_type(a)) for i, a in enumerate(args)])

        if origin in (list, tuple, set, frozenset, Sequence, AbstractSet):
            if len(item_types := {a for a in args if a is not Ellipsis}) != 1:
                raise UnsupportedTypeError(
                    f"Unsupported {hint}: items must be of one type"
                )
            return pa.list_(self.arrow_type(item_types.pop()))

        if origin in (dict, Mapping, frozendict):
            if len(args) != 2:  # typing.Dict, on its own
                raise UnsupportedTypeError(
                    f"Unsupported {hint}: say what its keys and values are"
                )
            key_type, item_type = (self.arrow_type(a) for a in args)
            if pa.types.is_nested(key_type):
                # Converted to unhashable lists or dicts
                raise UnsupportedTypeError(f"Unsupported {hint}: keys must be scalar")
            # In ascending order of key: see arrow_value
            return pa.map_(key_type, item_type, keys_sorted=True)

        if isinstance(hint, type):
            if issubclass(hint, Enum):
                return self.__value_type([m.value for m in hint], hint)
            if issubclass(hint, Decimal):
                return pa.decimal128(*_decimal_precision_scale(metadata))
            if (entry := self.__type_entry(hint)) is not None:
                return entry[0]
            if (hints := self.struct_fields(hint)) is not None:
                if not hints:
                    # Which Parquet cannot hold, and says so only when a file is written
                    raise UnsupportedTypeError(f"Unsupported {hint}: it has no fields")
                return pa.struct(self.__arrow_fields(hints))

        raise UnsupportedTypeError(f"Unsupported type {hint}")

    def arrow_value(self, value: Any, arrow_type: pa.DataType) -> Any:
        """Plain python data, e.g. pydantic's python mode serialisation, as pyarrow accepts it for arrow_type.

        Structs must already be dicts, but those of a tuple's items: they are not converted. A set's items, and a
        dict's keys, are in ascending order. Raises ValueError for a naive datetime with a time zone aware arrow_type,
        which pyarrow would otherwise silently treat as UTC, and for a time zone aware time, whose time zone pyarrow would
        silently drop.
        """
        return self.__converter(arrow_type)(value)

    def __converter(self, arrow_type: pa.DataType) -> Callable[[Any], Any]:
        """What converts values for arrow_type, as arrow_value does: made once for the type, so that a value is not
        asked what its type cannot need"""
        if (convert := self.__converters.get(arrow_type)) is not None:
            return convert

        # A value of one of these, where no struct, list or map is stored, is as pyarrow accepts it
        plain = frozenset(
            typ
            for typ in (str, int, float, bool, bytes, NoneType)
            if (entry := self.__type_entry(typ)) is None or entry[1] is None
        )

        def member(typ: pa.DataType) -> tuple[Callable[[Any], Any], bool]:
            return self.__converter(typ), not pa.types.is_nested(typ)

        if pa.types.is_struct(arrow_type):
            members = [(f.name, *member(f.type)) for f in arrow_type]

            def struct(value: Any) -> Any:
                if value is None:
                    return None
                if isinstance(value, tuple | list):
                    # A tuple of given items: see python_value
                    value = {str(i): v for i, v in enumerate(value)}
                get = value.get
                return {
                    name: v if leaf and type(v) in plain else convert(v)
                    for name, convert, leaf in members
                    for v in (get(name),)
                }

            convert = struct
        elif pa.types.is_map(arrow_type):
            (key, key_leaf), (item, item_leaf) = (
                member(arrow_type.key_type),
                member(arrow_type.item_type),
            )

            def mapping(value: Any) -> Any:
                if value is None:
                    return None
                items = {
                    k if key_leaf and type(k) in plain else key(k): v
                    if item_leaf and type(v) in plain
                    else item(v)
                    for k, v in value.items()
                }
                return dict(sorted(items.items(), key=lambda item: item[0]))

            convert = mapping
        elif pa.types.is_list(arrow_type):
            item, item_leaf = member(arrow_type.value_type)

            def items(value: Any) -> Any:
                if value is None:
                    return None
                items = [
                    v if item_leaf and type(v) in plain else item(v) for v in value
                ]
                return sorted(items) if isinstance(value, AbstractSet) else items

            convert = items
        else:
            aware = pa.types.is_timestamp(arrow_type) and arrow_type.tz is not None
            converters = self.__to_arrow

            def scalar(value: Any) -> Any:
                if value is None:
                    return None
                if isinstance(value, Enum):
                    value = value.value

                typ = type(value)
                if typ not in converters:
                    entry = self.__type_entry(typ)
                    converters[typ] = entry[1] if entry is not None else None
                if (to_arrow := converters[typ]) is not None:
                    value = to_arrow(value)

                # Checked once converted: a registered type may convert to either
                if (
                    aware
                    and isinstance(value, dt.datetime)
                    and value.utcoffset() is None
                ):
                    raise ValueError(
                        f"Naive datetime {value} for a time zone aware timestamp: use NaiveDatetime for no time zone"
                    )
                if isinstance(value, dt.time) and value.tzinfo is not None:
                    # Not converted to UTC: without a date, a time's offset may be unknown, e.g. for a ZoneInfo
                    raise ValueError(
                        f"Time zone aware time {value}: {arrow_type} has no time zone"
                    )
                return value

            convert = scalar

        self.__converters[arrow_type] = convert
        return convert

    def struct_fields(self, typ: type) -> Mapping[str, Any] | None:
        """The field type hints of a struct-like type, else None"""
        return next((f for s in self.__structs if (f := s(typ)) is not None), None)

    def __arrow_fields(self, hints: Mapping[str, Any]) -> list[pa.Field]:
        return [pa.field(name, self.arrow_type(hint)) for name, hint in hints.items()]

    def __type_entry(
        self, typ: type
    ) -> tuple[pa.DataType, Callable[[Any], Any] | None] | None:
        return next((e for t, e in self.__types.items() if issubclass(typ, t)), None)

    def __value_type(self, values: Sequence[Any], hint: Any) -> pa.DataType:
        # Enums and Literals are stored as their values, which must be of one type
        if len(types := {type(v) for v in values}) != 1:
            raise UnsupportedTypeError(
                f"Unsupported {hint}: values must be of one type"
            )
        return self.arrow_type(types.pop())

    def __changed(self):
        self.__schemas.clear()
        self.__to_arrow.clear()
        self.__converters.clear()


def _is_tuple(arrow_type: pa.DataType) -> bool:
    """Whether a struct is of a tuple's items: its fields are named by their positions, as those of no class are"""
    return pa.types.is_struct(arrow_type) and [f.name for f in arrow_type] == [
        str(i) for i in range(arrow_type.num_fields)
    ]


def holds_tuples(arrow_type: pa.DataType) -> bool:
    """Whether values of arrow_type may hold the struct of a tuple, which python_value makes a tuple of"""
    if _is_tuple(arrow_type):
        return True
    if pa.types.is_map(arrow_type):
        return holds_tuples(arrow_type.item_type)
    if pa.types.is_list(arrow_type):
        return holds_tuples(arrow_type.value_type)
    return pa.types.is_struct(arrow_type) and any(
        holds_tuples(f.type) for f in arrow_type
    )


def python_values(values: pa.Table | pa.ChunkedArray | pa.Array) -> list[Any]:
    """The values of an arrow array, or the rows of a table, as its to_pylist(maps_as_pydicts="strict") gives them:
    made a column at a time, which is several times faster of what holds structs, lists, maps or instants"""
    if isinstance(values, pa.Table):
        values = values.to_struct_array()
    if isinstance(values, pa.ChunkedArray):
        return [v for chunk in values.chunks for v in python_values(chunk)]

    arrow_type = values.type
    if pa.types.is_struct(arrow_type):
        names = [f.name for f in arrow_type]
        fields = [python_values(values.field(i)) for i in range(len(names))]
        # A struct of no fields has no column to give its length
        made = [dict(zip(names, row, strict=True)) for row in zip(*fields, strict=True)]
        made = made if fields else [{} for _ in range(len(values))]
    elif pa.types.is_list(arrow_type) or pa.types.is_map(arrow_type):
        spans = list(pairwise(values.offsets.to_pylist()))
        if pa.types.is_list(arrow_type):
            items = python_values(values.values)
            made = [items[start:end] for start, end in spans]
        else:
            keys, items = python_values(values.keys), python_values(values.items)
            made = [dict(zip(keys[s:e], items[s:e], strict=True)) for s, e in spans]
            if any(len(m) != e - s for m, (s, e) in zip(made, spans, strict=True)):
                # A key held twice, which pyarrow raises of
                return values.to_pylist(maps_as_pydicts="strict")
    elif (
        pa.types.is_timestamp(arrow_type)
        and arrow_type.unit == "us"
        and arrow_type.tz in (None, "UTC")
    ):
        # As pyarrow gives it, so of its time zone
        epoch = pa.scalar(0, arrow_type).as_py()
        return [
            None if v is None else epoch + dt.timedelta(microseconds=v)
            for v in values.cast(pa.int64()).to_pylist()
        ]
    elif pa.types.is_nested(arrow_type):
        return values.to_pylist(maps_as_pydicts="strict")
    else:
        # Not as above, which pyarrow is many times slower to give even of what holds no map
        return values.to_pylist()

    if values.null_count:
        valid = values.is_valid().to_pylist()
        made = [v if ok else None for v, ok in zip(made, valid, strict=True)]
    return made


def python_value(value: Any, arrow_type: pa.DataType) -> Any:
    """A value read from arrow_type, as pydantic validates it: the struct of a tuple's items, as a tuple of them"""
    if value is None:
        return None
    if pa.types.is_struct(arrow_type):
        items = {f.name: python_value(value.get(f.name), f.type) for f in arrow_type}
        # Absent fields, e.g. added since it was written, stay absent
        items = {name: item for name, item in items.items() if name in value}
        return tuple(items.values()) if _is_tuple(arrow_type) else items
    if pa.types.is_map(arrow_type):
        return {k: python_value(v, arrow_type.item_type) for k, v in value.items()}
    if pa.types.is_list(arrow_type):
        return [python_value(v, arrow_type.value_type) for v in value]
    return value


def _decimal_precision_scale(metadata: tuple[Any, ...]) -> tuple[int, int]:
    # pydantic's max_digits/decimal_places, directly in the metadata or within a FieldInfo
    for constraint in (c for m in metadata for c in (m, *getattr(m, "metadata", ()))):
        digits = getattr(constraint, "max_digits", None)
        places = getattr(constraint, "decimal_places", None)
        if places is not None:
            # max_digits includes the decimal places, as does precision the scale
            return digits or _DECIMAL_PRECISION, places
        if digits is not None:
            # Otherwise of no fixed scale: e.g. max_digits=5 allows 12345 and 0.00001
            raise UnsupportedTypeError(
                f"Decimal max_digits={digits} needs decimal_places, to fix the scale of decimal128"
            )

    return _DECIMAL_PRECISION, _DECIMAL_SCALE
