import datetime as dt
from collections.abc import Coroutine
from contextvars import ContextVar
from dataclasses import InitVar, fields, make_dataclass
from hashlib import sha512
from typing import (
    Annotated,
    Any,
    Literal,
    Self,
    TypeVar,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

from orjson import OPT_SORT_KEYS, dumps
from pydantic import (
    ConfigDict,
    GetCoreSchemaHandler,
    SerializationInfo,
    SerializerFunctionWrapHandler,
)
from pydantic_core import CoreSchema, PydanticSerializationError, core_schema

from .persistable_id import PersistableId
from .persistable_store import PersistableStore, ReadBatch, UnknownObjectError
from .type_registry import TypeRegistry, UnregisteredTypeError
from .typed_cache import type_adapter, typed_cache


class _IdFieldIndicator: ...


T = TypeVar("T")
IdField = Annotated[T, _IdFieldIndicator]

_ID_ONLY = "id_only"


# The objects whose ids are being computed, outermost first
_COMPUTING_IDS: ContextVar[tuple[Any, ...]] = ContextVar("_COMPUTING_IDS", default=())


class _Columns:
    """A class's stand-in for queries, as its attribute c: see query.columns"""

    def __get__[T](self, obj: Any, owner: type[T]) -> type[T]:
        # Not of a class which is still being made: dataclass and pydantic take an attribute of the name of a field,
        # as one named c would have this, to be the field's default
        if not {"__dataclass_fields__", "__pydantic_fields__"} & vars(owner).keys():
            raise AttributeError("c")
        from .query import columns  # Lazily: it needs sqlalchemy

        return columns(owner)


@typed_cache
class _RegisteredName:
    """The tag which names a class in a DiscriminatedUnion, as pydantic-addons asks for it: the name the class is
    registered under. So the class may be moved or renamed, and what was written of it still be read. A class
    which is not registered gives None, and is named by its module and name instead"""

    def __get__(self, obj: Any, cls: type) -> str | None:
        # A class which holds its own objects in Arrow tables, as dataclass-native's do, fixed its tag when it was
        # defined, which is before it could be registered. It keeps that tag, so that the two agree
        if hasattr(cls, "__arrow_tables__"):
            return None
        try:
            return TypeRegistry().registered_name(cls)
        except UnregisteredTypeError:
            return None


def _may_hold_sets(id_type: type) -> bool:
    """Whether a set may be among the values which an id of id_type is made of"""
    schema = repr(type_adapter(id_type).core_schema)
    return "'type': 'set'" in schema or "'type': 'frozenset'" in schema


def _in_order(values: Any, shaped: Any) -> Any:
    """The values an id is made of, as JSON, with the items of each set put in a fixed order. A set has no order of
    its own, and Python gives its items in one which differs from process to process: so equal objects would
    otherwise have different ids. shaped is the same values as Python has them, which tells a set from a list"""
    if isinstance(shaped, set | frozenset):
        if any(_holds_set(item) for item in shaped):
            raise TypeError(
                "A set within a set cannot be part of an id, as its items cannot be put in order"
            )
        return sorted(values, key=lambda item: dumps(item, option=OPT_SORT_KEYS))
    if isinstance(shaped, dict) and isinstance(values, dict):
        # Paired in order, as JSON's keys are not Python's
        return {
            key: _in_order(value, of)
            for (key, value), of in zip(values.items(), shaped.values(), strict=True)
        }
    if isinstance(shaped, list | tuple) and isinstance(values, list):
        return [_in_order(value, of) for value, of in zip(values, shaped, strict=True)]
    return values


def _holds_set(shaped: Any) -> bool:
    if isinstance(shaped, set | frozenset):
        return True
    if isinstance(shaped, dict):
        return any(_holds_set(v) for v in shaped.values())
    return isinstance(shaped, list | tuple) and any(_holds_set(v) for v in shaped)


class Referent:
    """What a Reference may be to: an object which has an id. What holds the reference stores that id.

    A Persistable is one, and is itself stored: reading what refers to it loads it by its id. One which is not a
    Persistable, as a Timelined is not, is not stored. Its id says all there is to it, and it is made again from
    the id by its class's _of_id.
    """

    @property
    def object_id(self) -> PersistableId:
        raise NotImplementedError

    @classmethod
    def _of_id(cls, object_id: PersistableId) -> Self:
        """The object which has an id, of a class whose objects are not stored"""
        raise NotImplementedError


class Persistable(Referent):
    # Not annotated, so that they are not fields
    __object_entry_time = None
    __object_effective_time = None
    __tag__ = _RegisteredName()

    c = _Columns()
    """A stand-in for the class, whose attributes are the query columns of its fields: Trade.c.notional > 1e6. As
    query.columns gives. Not of a class with a field named c which has a default, whose attribute that is"""

    def __hash__(self):
        return hash(self.object_id)

    @property
    def object_entry_time(self) -> dt.datetime | None:
        """The entry time of the persisted version of this object, if it was read or written, else None"""
        return self.__object_entry_time

    def _set_object_entry_time(self, entry_time: dt.datetime):
        # Not setattr, which frozen dataclasses disallow
        object.__setattr__(self, "_Persistable__object_entry_time", entry_time)

    @property
    def object_effective_time(self) -> dt.datetime | None:
        """The effective time of the persisted version of this object, if it was read or written, else None"""
        return self.__object_effective_time

    def _set_object_effective_time(self, effective_time: dt.datetime):
        object.__setattr__(self, "_Persistable__object_effective_time", effective_time)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        def serialise(
            value: Persistable,
            serialiser: SerializerFunctionWrapHandler,
            info: SerializationInfo,
        ) -> Any:
            # With id_only in the context, nested Persistables serialise as their object_id. Its value is
            # the root object being serialised, which is exempt: a Unique is its own id_type
            root = (info.context or {}).get(_ID_ONLY)
            if root is not None and value is not root:
                return str(value.object_id)
            return serialiser(value)

        # Serialising via its schema, keeping any serialiser of its own, e.g. a model_serializer
        schema = handler(source)
        return {
            **schema,
            "serialization": core_schema.wrap_serializer_function_ser_schema(
                serialise, info_arg=True, schema=schema
            ),
        }  # pyright: ignore[reportReturnType]

    @classmethod
    def id_type(cls) -> type:
        """The type identifying objects of this class: a generated dataclass of the id fields
        for an `Identifiable`, the class itself for a `Unique`."""
        raise NotImplementedError

    @classmethod
    def _object_id(cls, source: Any) -> PersistableId:
        # source is either the id fields, as a dict, or an instance of id_type
        adapter = type_adapter(cls.id_type())
        id_value = adapter.validate_python(source)
        context = {_ID_ONLY: id_value}
        values = adapter.dump_python(id_value, mode="json", context=context)
        if _may_hold_sets(cls.id_type()):
            # As Python has them, which tells which lists were sets
            shaped = adapter.dump_python(id_value, mode="python", context=context)
            values = _in_order(values, shaped)
        name = sha512(dumps(values, option=OPT_SORT_KEYS)).hexdigest()

        return PersistableId(name, typ=cls)

    @property
    def object_id(self) -> PersistableId:
        computing = _COMPUTING_IDS.get()
        if (
            start := next((i for i, o in enumerate(computing) if o is self), None)
        ) is not None:
            cycle = " -> ".join(
                type(o).__qualname__ for o in (*computing[start:], self)
            )
            # Raised as is through the serialisers of the objects referencing self, unlike other exceptions
            raise PydanticSerializationError(f"Reference cycle in id fields: {cycle}")

        token = _COMPUTING_IDS.set((*computing, self))
        try:
            id_type = self.id_type()
            return self._object_id(
                self
                if isinstance(self, id_type)
                else {f.name: getattr(self, f.name) for f in fields(id_type)}
            )
        finally:
            _COMPUTING_IDS.reset(token)

    @overload
    @classmethod
    def read(
        cls,
        db: PersistableStore,
        /,
        *,
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
        is_async: Literal[False] = False,
        **kwargs,
    ) -> Self: ...

    @overload
    @classmethod
    def read(
        cls,
        db: PersistableStore,
        /,
        *,
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
        is_async: Literal[True],
        **kwargs,
    ) -> Coroutine[Any, Any, Self]: ...

    @classmethod
    def read(
        cls,
        db: PersistableStore,
        /,
        *,
        effective_time: dt.datetime = dt.datetime.max,
        entry_time: dt.datetime = dt.datetime.max,
        is_async: bool = False,
        **kwargs,
    ) -> Self | Coroutine[Any, Any, Self]:
        object_id = cls._object_id(kwargs)
        if is_async:
            return ReadBatch.current().enqueue(
                db, cls, object_id, kwargs, effective_time, entry_time
            )

        # Not within the try: a KeyError raised reading is not an unknown object
        objects = db.read([object_id], effective_time, entry_time)
        try:
            # Of cls, as its id says
            return cast(Self, objects[object_id])
        except KeyError:
            raise UnknownObjectError(cls, kwargs, object_id) from None

    def write(
        self,
        db: PersistableStore,
        effective_time: dt.datetime = dt.datetime.max,
        force_overwrite: bool = False,
    ) -> None:
        db.write([self], effective_time=effective_time, force_overwrite=force_overwrite)

    @classmethod
    def delete(
        cls,
        db: PersistableStore,
        /,
        *,
        effective_time: dt.datetime = dt.datetime.max,
        force_overwrite: bool = False,
        **kwargs,
    ) -> None:
        """Reads the object with the given id fields, then deletes it: see del_"""
        cls.read(db, **kwargs).del_(db, effective_time, force_overwrite)

    def del_(
        self,
        db: PersistableStore,
        effective_time: dt.datetime = dt.datetime.max,
        force_overwrite: bool = False,
    ) -> None:
        """Marks this object deleted: see PersistableStore.delete. Writing it again restores it"""
        db.delete(
            [self], effective_time=effective_time, force_overwrite=force_overwrite
        )


def _check_id_type(cls: type[Persistable]):
    try:
        cls.id_type()  # Validates the id fields
    except NameError:
        pass  # A forward reference, e.g. to cls itself, which is not defined yet: validated on first use instead


class Identifiable(Persistable):
    def __init_subclass__(cls, abstract: bool = False, **kwargs):
        """abstract: pass True for a base class that declares no id fields itself and leaves them to its
        subclasses, e.g. class Base(Identifiable, abstract=True)"""
        super().__init_subclass__(**kwargs)
        if not abstract:
            _check_id_type(cls)

    @classmethod
    @typed_cache
    def id_type(cls) -> type:
        id_hints = {}
        for name, hint in get_type_hints(cls, include_extras=True).items():
            # Unwrap InitVar[IdField[X]], so that it is caught along with IdField[InitVar[X]]
            inner = hint.type if (init_var := isinstance(hint, InitVar)) else hint
            if get_origin(inner) is Annotated and _IdFieldIndicator in get_args(inner):
                if init_var or isinstance(get_args(inner)[0], InitVar):
                    raise TypeError(f"{cls!r}: IdField {name} cannot be an InitVar")
                id_hints[name] = hint

        if not id_hints:
            raise TypeError(f"{cls!r} does not define any id fields")

        return make_dataclass(
            f"{cls.__name__}Id",
            id_hints.items(),
            frozen=True,
            # Unknown fields must be an error, rather than being silently dropped by validation
            namespace={"__pydantic_config__": ConfigDict(extra="forbid")},
        )


class Unique(Persistable):
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _check_id_type(cls)

    @classmethod
    @typed_cache
    def id_type(cls) -> type[Self]:
        if init_vars := [
            n for n, h in get_type_hints(cls).items() if isinstance(h, InitVar)
        ]:
            raise TypeError(
                f"{cls!r}: a Unique cannot have InitVars: {', '.join(init_vars)}"
            )
        return cls
