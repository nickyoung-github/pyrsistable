from typing import Annotated, Any, TypeVar, get_args, get_origin

import pyarrow as pa
from pydantic import GetCoreSchemaHandler
from pydantic_addons import SHARED
from pydantic_core import CoreSchema
from pydantic_core.core_schema import (
    SerializationInfo,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    with_info_wrap_validator_function,
    wrap_serializer_function_ser_schema,
)

from .arrow import dataclass_fields, pydantic_fields
from .persistable import _ID_ONLY, Persistable, Referent
from .persistable_id import PersistableId

# Context keys
RESOLVER = "resolver"
COLLECTOR = "collector"


class ReferenceResolver:
    """Resolves references when reading, to the objects in resolved: which are loaded before those referencing them
    are validated, as a record holds the ids of what it references. If not resolve, references are left as their ids:
    as only validating needs, since a field which is an id may not be read, if its class holds its fields natively.
    """

    def __init__(self, resolve: bool = True):
        self.resolve = resolve
        self.resolved: dict[PersistableId, Persistable] = {}

    def get(self, object_id: PersistableId) -> Persistable | PersistableId:
        if not self.resolve:
            return object_id
        if not issubclass(object_id.typ, Persistable):
            # A Referent which is not stored, and so was not loaded: made from its id
            return object_id.typ._of_id(object_id)
        try:
            return self.resolved[object_id]
        except KeyError:
            # A ValueError, so that pydantic raises a ValidationError
            raise ValueError(f"{object_id} is referenced, but was not loaded") from None


class ReferenceCollector:
    """Collects referenced objects when writing, so that they are persisted too.

    Each object's id is computed once, however often it is referenced. Ids are as their text, which is what is
    persisted of them: and is hashed and compared without calling Python, as each is many times in a write. Set
    referrer to the id of the object being serialised to record what it references in graph. Ids of unequal objects
    sharing them are added to conflicts. instances holds every instance of each object, as equal instances may be
    distinct, and ids the id which each text is of.
    """

    def __init__(self):
        # By id(obj), which is safe as the objects outlive the write
        self.__ids: dict[int, str] = {}
        self.ids: dict[str, PersistableId] = {}
        self.instances: dict[str, list[Persistable]] = {}
        self.__new: dict[str, Persistable] = {}
        self.referrer: str | None = None
        self.graph: dict[str, set[str]] = {}
        self.conflicts: set[str] = set()

    def add(self, obj: Persistable) -> str:
        if (object_id := self.__ids.get(id(obj))) is None:
            of = obj.object_id
            object_id = self.__ids[id(obj)] = str(of)
            if (instances := self.instances.get(object_id)) is None:
                self.ids[object_id] = of
                self.instances[object_id] = [obj]
                self.__new[object_id] = obj
            else:
                if instances[0] != obj:
                    # Not raised here, as pydantic would wrap the error
                    self.conflicts.add(object_id)
                instances.append(obj)

        if self.referrer is not None:
            self.graph.setdefault(self.referrer, set()).add(object_id)

        return object_id

    def take(self) -> dict[str, Persistable]:
        """Objects added since the last take, by id"""
        new, self.__new = self.__new, {}
        return new


class _Reference:
    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: type[Persistable], handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        schema = handler(source_type)

        def validate(
            value: Any, validator: ValidatorFunctionWrapHandler, info: ValidationInfo
        ) -> Any:
            if not isinstance(value, str | PersistableId):
                return validator(value)  # An instance, or one persisted by value

            resolver: ReferenceResolver | None = (info.context or {}).get(RESOLVER)
            if resolver is None:
                # A ValueError, so that pydantic raises a ValidationError
                raise ValueError(
                    f"{value!r} is a persisted reference: resolving it needs a context containing "
                    f"{{{RESOLVER!r}: ReferenceResolver}}"
                )

            # A persisted reference: validated as source_type, unless it resolves to its id for now
            resolved = resolver.get(
                value
                if isinstance(value, PersistableId)
                else PersistableId.parse(value)
            )
            return (
                resolved if isinstance(resolved, PersistableId) else validator(resolved)
            )

        def serialise(
            value: Persistable | Referent,
            serialiser: SerializerFunctionWrapHandler,
            info: SerializationInfo,
        ) -> Any:
            if isinstance(value, PersistableId):
                return str(value)  # Left unresolved by a ReferenceResolver

            context = info.context or {}
            collector: ReferenceCollector | None = context.get(COLLECTOR)
            if not isinstance(value, Persistable) and (
                collector or _ID_ONLY in context
            ):
                # Its id, wherever that of a Persistable would be given. It is not collected, so not written
                return str(value.object_id)
            if collector is None or not isinstance(value, Persistable):
                # Serialise by value, via the schema so that any context still applies
                return serialiser(value)

            return collector.add(value)

        return with_info_wrap_validator_function(
            validate,
            schema,
            serialization=wrap_serializer_function_ser_schema(
                serialise, schema=schema, info_arg=True
            ),
        )


def reference_arrow_type(
    _: Any, __: Any, metadata: tuple[Any, ...]
) -> pa.DataType | None:
    """For an ArrowConverter: a Reference is persisted as its object id"""
    return pa.string() if any(isinstance(m, _Reference) for m in metadata) else None


def shared(hint: Any, within: frozenset[type] = frozenset()) -> str | None:
    """Where a type hint holds, however deeply, what is Shared but not a Reference: as a path of the fields to it,
    or None if it does not. That says that an object is not a copy of what holds it, which only a Reference is
    persisted as"""
    metadata = ()
    while get_origin(hint) is Annotated:
        hint, *extra = get_args(hint)
        metadata += tuple(extra)
    if SHARED in metadata and not any(isinstance(m, _Reference) for m in metadata):
        return ""
    if isinstance(hint, type) and hint not in within:
        fields = pydantic_fields(hint) or dataclass_fields(hint) or {}
        held = ((name, shared(h, within | {hint})) for name, h in fields.items())
    else:
        held = ((None, shared(h, within)) for h in get_args(hint) if h is not ...)
    for name, path in held:
        if path is not None:
            return ".".join(filter(None, (name, path)))
    return None


__REFERENCE = _Reference()
T = TypeVar("T", bound=Referent)
Reference = Annotated[T, SHARED, __REFERENCE]
"""
The object is persisted of itself, and what holds it persists its id. It is a Shared, of pydantic-addons, which says
that it is not a copy of what holds it: so that whatever else reads annotations, as dataclass-native does to hold
objects natively, holds the object which was given. A Referent which is not a Persistable is not persisted at all: only
its id is, by what holds it
"""
