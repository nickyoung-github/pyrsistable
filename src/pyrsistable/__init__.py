from pydantic_addons import DiscriminatedUnion

from .arrow import ArrowConverter, UnsupportedTypeError
from .fs_store import FSStore, RecordFormat, persistable_arrow_converter
from .persistable import Identifiable, IdField, Referent, Unique
from .persistable_id import PersistableId
from .persistable_store import (
    IncompatibleSchemaError,
    PersistableStore,
    UnknownObjectError,
    WriteConflictError,
)
from .persistable_store_base import ObjectRecord, PersistableStoreBase
from .reference import Reference
from .type_registry import RegistrationError, TypeRegistry, UnregisteredTypeError
from .union_store import UnionStore

__all__ = (
    "ArrowConverter",
    "DiscriminatedUnion",
    "FSStore",
    "IdField",
    "Identifiable",
    "IncompatibleSchemaError",
    "ObjectRecord",
    "PersistableId",
    "PersistableStore",
    "PersistableStoreBase",
    "RecordFormat",
    "Reference",
    "Referent",
    "RegistrationError",
    "TypeRegistry",
    "UnionStore",
    "Unique",
    "UnknownObjectError",
    "UnregisteredTypeError",
    "UnsupportedTypeError",
    "WriteConflictError",
    "persistable_arrow_converter",
)
