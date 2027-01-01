# pyrsistable: low effort persistence of python objects

`pyrsistable` provides a mechanism for easily persisting python objects with as little boilerplate as possible. It is primarily aimed at object models defined using the standard library `dataclass`.

Any type that `pydantic.TypeAdapter` can handle (dataclasses, pydantic models etc.) can be made persistable.
Objects are persisted as JSON or Parquet (with some caveats, see [Parquet](#parquet)). It could likely be extended
to handle `attrs`, [msgspec](https://pypi.org/project/msgspec) etc quite easily.

## Contents

- [Defining persistable objects](#defining-persistable-objects)
  - [`TypeRegistry`](#typeregistry)
  - [`Persistable`](#persistable)
  - [`Reference`](#reference)
  - [Polymorphism](#polymorphism)
- [Storing persistable objects](#storing-persistable-objects)
  - [Writing](#writing)
  - [Reading](#reading)
  - [Querying](#querying)
  - [Deleting](#deleting)
  - [Bitemporality](#bitemporality)
  - [`UnionStore`](#unionstore)
  - [Timelined objects](#timelined-objects)
  - [Schema evolution](#schema-evolution)
  - [JSON](#json)
  - [Parquet](#parquet)
  - [SQL](#sql)
  - [Delta](#delta)
- [Where it has been tested](#where-it-has-been-tested)
- [Performance](#performance)
- [Viewing persistable objects](#viewing-persistable-objects)
  - [Trying it](#trying-it)
  - [The service](#the-service)
  - [The app](#the-app)

## Defining persistable objects

### `TypeRegistry`
Persistable types must be registered with `TypeRegistry`, a singleton:

```python
from pathlib import Path
from pyrsistable import TypeRegistry

TypeRegistry().register("Dog", Dog, root=Path("Animals"))
```

`register` also accepts an `importlib.metadata.EntryPoint`, which is only loaded when the type is needed.
Registering a name again raises a `RegistrationError`, unless `replace=True`, e.g. for a class redefined in a notebook.
While we could have avoided a registry, the alternative is persisting implementation-specific info,
such as the module and class names, making code refactoring very difficult.
The optional `root` groups types, e.g., you might specify a root of `Animals` for classes `Dog`, `Cat`, `Bunyip` etc.
See [DiscriminatedUnion](#discriminatedunion) for another use of root.

### `Persistable`
`Persistable` is the abstract base class for persistable objects. It provides an `object_id`, a `PersistableId`,
which is the type's registered name and a hash of the object's id fields, e.g. `Dog/3f2a...`.
Where an object's id fields contain other `Persistable` instances, only their `object_id`s contribute to the parent id.
The items of a set among the id fields are put in order first, so that equal sets give the same id.

There are two species of `Persistable`:

- `Unique` - As the name suggests, this is the base for types where all fields form the id. E.g.,
```python
@dataclass
class Address(Unique):
    street_number: str  # Could be 221B, for example
    street_name: str
    town: str
    postcode: str
    country: Country
```
- `Identifiable` - A base class for objects where a subset of fields form their id. Such fields
are declared using `IdField`. E.g.,
```python
@dataclass
class Customer(Identifiable):
    name: IdField[str]
    address: Address
```

Either can equally be a pydantic `BaseModel`. `InitVar` is not allowed in id fields (or anywhere in a `Unique`),
as they are not persisted: a `TypeError` is raised when the class is defined.

### `Reference`
In classes which have user-defined types as attributes, do we want those nested objects to be persisted
by value in the parent object's payload or saved separately, with the parent persisting a reference?
The answer is very much, "it depends". If you definitely want the nested payload to be embedded, that is
easy: simply declare your type like `Customer` above. However, you could instead write it as:

```python
@dataclass
class Customer(Identifiable):
    name: IdField[str]
    address: Reference[Address]
```

This means that if we had multiple customers (e.g. family members) living at the same address,
when persisting those customers, the `Address` would be persisted once and shared, with its `object_id`
saved in the `Customer` payload.

A `Reference` may be a union of `Persistable` types, e.g. `Reference[Dog | Cat]`, as the `object_id` identifies
the type. `Reference` may also be optional or nested in containers, e.g. `tuple[Reference[Address], ...]`.
A type may reference itself, e.g. `next: "Reference[Node] | None"`, but objects may not form a reference cycle:
writing one raises a `ValueError`, as it could not be read back.

A `Reference` is a kind of `Shared`, from [pydantic-addons](https://github.com/nickyoung-github/pydantic-addons).
`Shared` marks a field whose object is shared with others, not a copy that belongs to the object holding it. A field
that is `Shared` but not a `Reference` is not supported, because each object holding it would persist its own copy.
Persisting one raises an `UnsupportedTypeError`. Use a `Reference` instead. If the objects have no ids of their own,
make their class `Unique`.

Reading always resolves persisted references, loading them in one read per level of nesting. Each object's record
holds the ids of the objects it references, so they are loaded before the object is validated. Its `__post_init__`
(or `model_post_init`) therefore sees the referenced objects, just as it did when the object was first made.

### Polymorphism
Polymorphism in persisted classes tends to work quite badly and is best avoided. Persistable objects
often also get used in contexts where we need to know a schema, such as web services using OpenAPI.

A better approach is to declare the valid types using a python `Union`. pydantic can try and infer the
actual type on deserialisation but it can be preferable to indicate that explicitly. The recommended mechanism for this is `DiscriminatedUnion` from [pydantic-addons](https://github.com/nickyoung-github/pydantic-addons).

```python
@dataclass
class Kennel(Identifiable):
    name: IdField[str]
    pet: DiscriminatedUnion[Dog, Cat]
```

The value is stored with a tag that says which member it is. For a registered `Persistable` class the tag is its
registered name, e.g. `Dog`, so the class can be renamed or moved to another module and its stored objects are still
read. It does not matter whether the class is registered before or after the class that holds it is defined, as long
as it is registered before an object that holds it is written, read or asked for its `object_id`. Any other class is
tagged with its module and class name, unless pydantic-addons' `tagged` gives it another. A class that is also
dataclass-native's `@native` keeps the tag that gives it, `@native(tag=...)`.

`DiscriminatedUnion` can be combined with `__subclasses__` to implement a pseudo polymorphism, with two
major caveats:
1. Static type checkers like pyright do not like it as the type is determined at runtime
2. You need to ensure that all subclasses of your base have been imported

For `Persistable` types `TypeRegistry.types_for_root` can help with 2., e.g.:

```python
Animals = DiscriminatedUnion[TypeRegistry().types_for_root(Path("Animals"))]
```

## Storing persistable objects

`PersistableStore` is the interface of an object store, such as a database. `PersistableStoreBase` implements it
over records, which its subclasses store and query. Each record holds:

- `_object_id`: the object's id
- `_effective_time` and `_entry_time` (see [Bitemporality](#bitemporality))
- `_host` and `_user`: where it was written, and by whom
- `_active`: false if the object has been deleted
- `_references`: the ids of the objects it references
- `_data`: the object itself

The fields are prefixed with `_` so that a store may hold them alongside the object's own fields.

Three stores are provided:

- `FSStore`, described below, writes files
- `DeltaStore` is an `FSStore` whose files are Delta tables (see [Delta](#delta))
- `SQLStore` uses a SQL database (see [SQL](#sql))

`FSStore` writes objects into directories, formed
from the store's root, the `TypeRegistry` root and registered name.
Each write creates a new file per type. The file is named by the timestamp of the write, which is the `_entry_time`
of its records, and a unique suffix, because concurrent writers may share a timestamp.

Files are written in an order in which objects follow those they reference. So a write in progress, or one that
fails part way, never leaves a reference to an object that has not been written. If types reference each other, a
type may get more than one file.

Reading uses `duckdb` to read the stored Parquet/JSON files. Objects can be read by id from either format, and
queried by their fields (see [Querying](#querying)). `duckdb` writes the files too, by
the same route and with the same credentials as it reads them. The exception is a local disk, which is written to
directly. A file is only listed once it is whole.

A nightly job to compact the timestamped files into a single file will improve read performance (see
[Performance](#performance)). `store.compact()` does so, for each type.

- Every version is kept, so reads as of an earlier time give the same answers as before
- For Parquet, files are merged separately for each schema the type has been written with. A field added since then
  still reads as its default
- A file of 256 MB or more is left as it is, so that all of a type's objects are not written again each time
- `duckdb` merges the files. It reads Parquet files as it writes, so they are not all held in memory at once.
  JSON files are merged in memory
- The merged files are then deleted. A read that had already listed one of them is made again, from the file they
  were merged into
- It is meant to be run when nothing is being written. Anything written while files are being merged is left until
  next time

`FSStore` uses [fsspec](https://pypi.org/project/fsspec/), which supports a wide range of file systems.

For S3, install `pyrsistable[s3]`, which brings [s3fs](https://pypi.org/project/s3fs/). duckdb reads and writes
the files itself, which is several times faster than reading them through fsspec. `compact()` uses s3fs to list
the files and to remove those it has merged, which duckdb cannot do. duckdb uses the credentials and region in the
environment, e.g. those of `AWS_PROFILE`, as s3fs does.

duckdb installs its extensions for S3 when they are first used. If it cannot, or the store uses another endpoint,
files are read and written through fsspec, as they are on any other file system. Where duckdb cannot download its
extensions at that point, install them beforehand, e.g. when an image is built:
`duckdb.install_extension("httpfs")` and `duckdb.install_extension("aws")`.

A store at a `sharepoint://` address is in a SharePoint document library or a OneDrive. duckdb reads and writes it
itself, with its [sharepoint extension](https://duckdb.org/community_extensions/extensions/sharepoint), so no fsspec
driver is needed. The extension is installed from duckdb's community repository when it is first used. It retries
requests that Microsoft refuses for being too many, and keeps what it has read.

To install the extension beforehand, e.g. when an image is built, so that nothing is fetched when a store is first
used:

```
python -c "import duckdb; duckdb.install_extension('sharepoint', repository='community')"
```

It is installed for one version of duckdb and one user account, so run it again after upgrading duckdb.

```python
store = FSStore("sharepoint://ObjectStore/prod")
```

The path is within a document library or a drive. A duckdb secret says which one, and holds the credentials. Make
the secret once, and duckdb keeps it:

```python
from pyrsistable.sharepoint import connection

connection().sql("""
    CREATE PERSISTENT SECRET (TYPE sharepoint, PROVIDER device_code,
        TENANT_ID 'contoso.onmicrosoft.com', CLIENT_ID '...',
        SITE_URL 'https://contoso.sharepoint.com/sites/Sales')
""")
```

The [extension's documentation](https://github.com/DataZooDE/duckdb-sharepoint#authentication) describes the app
registration this needs, and the other ways to sign in.

The extension reads and writes files, but a store needs more than it gives. pyrsistable adds:

- **A file system over the extension**, so that a store's listings, its schema files and its compaction go through
  the extension too. No second driver or sign-in is needed
- **A cheap listing.** The extension finds what a glob matches by listing every folder from the top of the library
  down. Its list of a folder's changes, given nothing to start from, reads through the whole library. So a store
  keeps a list of its own files and asks only for what has changed since, which is one request for each type read,
  however many files the library holds
- **Files by name.** duckdb is given the files to read by name, not as a glob, for the same reason
- **Files that never change.** The extension is told that a store's files are never changed once written. It then
  asks about each file once, not each time it is opened
- **More patience.** If Microsoft still refuses a request for there having been too many (HTTP 429) after the
  extension's own retries, it is made again after a wait, up to three times
- **No telemetry.** The extension reports anonymously that it has been loaded, unless it is told not to.
  pyrsistable tells it not to, by setting `DATAZOO_DISABLE_TELEMETRY` in the process before loading it

Note:

- duckdb keeps a persistent secret in its secret directory, in plain text
- A file is written whole. A removed file goes to the recycle bin, and a folder is left when its files are removed
- `DeltaStore` cannot be used there, as delta-rs does not read SharePoint

### Writing

```python
from pyrsistable import FSStore, RecordFormat

# Parquet is the default
store = FSStore("file:///users/hades/ObjectStore", record_format=RecordFormat.Parquet)
best_boy = Dog(name="Cerberus")
best_boy.write(store)
```

Will result in:

```
/users/hades/ObjectStore                               # FSStore root
    /Animals                                           # TypeRegistry root
        /Dog                                           # TypeRegistry registered_name
            /2026-11-08T13~01~55.249821+00~00-3f9c1a2b.parquet  # Entry time (: is not valid on all file systems) and a unique suffix
```

If you save an object which contains references, multiple objects may be written:

```python
blofeld = Customer(
    name="Blofeld, Ernst S.",
    address=Address(
        street_number="1",
        street_name="The Hollowed Out Volcano",
        town="",
        postcode="HV1 1ZZ",
        country=Country.Krakatoa,
    ),
)
blofeld.write(store)
```

This would create:

```
/users/hades/ObjectStore                           # FSStore root
    /Customer                                      # TypeRegistry registered_name
        /2026-11-08T13~01~55.249821+00~00-3f9c1a2b.parquet  # File name
    /Address                                       # TypeRegistry registered_name
        /2026-11-08T13~01~55.249821+00~00-3f9c1a2b.parquet  # File name
```

#### Overwriting
Each object that is read or written records the entry time of its persisted version, as `object_entry_time`. It is
`None` for an object that was constructed anew or made by `dataclasses.replace`. `write` checks the objects written,
and those they reference, against their persisted versions:

- Unchanged objects are not written again. The exception is an object whose persisted version has a later effective
  time than the write's, e.g. one referenced by an object that is being backdated. A read as of the write's
  effective time would not find it, so it is written again
- An object that is out of date raises a `WriteConflictError`. It is out of date if it has been persisted again,
  e.g. by someone else, since the version you hold
- If the store requires it (`require_load_of_existing=True`), an object that is persisted, but that you neither
  read nor wrote, raises a `WriteConflictError` instead of overwriting the persisted version. An object constructed
  from its id fields is an example

```python
store = FSStore("s3://prod/ObjectStore", require_load_of_existing=True)
```

`write(..., force_overwrite=True)` asks the store to write such objects anyway. How a store treats this is up to it:
`FSStore` warns and writes them.

### Reading
Read an object by its type and id fields with `Persistable.read`:

```python
best_boy = Dog.read(store, name="Cerberus")
address = Address.read(store, street_number="1", ...)  # A Unique's id fields are all its fields
```

`UnknownObjectError` (a `KeyError`) is raised if there is no such object.
Unknown or missing id fields raise a pydantic `ValidationError`.

To read several objects, possibly of different types, in one go, pass `is_async=True` to get coroutines and await them
together. Reads from the same store (as of the same times) are batched into one `PersistableStore.read`:

```python
best_boy, blofeld = store.read_all(
    Dog.read(store, name="Cerberus", is_async=True),
    Customer.read(store, name="Blofeld, Ernst S.", is_async=True),
)
```

`read_all` runs them with `asyncio.run`, or on the `loop` you supply. Within your own async code, use e.g.
`asyncio.gather`.

`PersistableStore.read` reads by `PersistableId`, returning a dict of the objects found:

```python
loaded = store.read([best_boy.object_id, blofeld.object_id])
```

### Querying
`PersistableStore.exec` reads the objects of a type that meet conditions on their fields. Build the query with
`select`, from `pyrsistable.query` (install `pyrsistable[sql]`). Each class has an attribute `c`, a stand-in for
the class whose attributes are query columns, one for each field. The columns are SQLAlchemy's, so conditions are
written and combined with its operators:

```python
from pyrsistable.query import col, columns, select

store.exec(select(Address).where(Address.c.postcode == "HV1 1ZZ", Address.c.town == ""))
store.exec(select(Customer).where(col(Customer.c.name).startswith("Blofeld")))
# By the fields of the objects which fields hold, embedded or by Reference, to any depth
store.exec(select(Customer).where(Customer.c.address.country == Country.Krakatoa))
# By a referenced object itself, or its id
store.exec(select(Customer).where(Customer.c.address == lair))
# Or by a function, which is given the stand-in
store.exec(select(Customer).where(lambda c: c.address.country == Country.Krakatoa))
```

[examples/example-query.py](examples/example-query.py) runs queries of each kind, in a store of each.

The class's own attributes are unchanged: `Customer.name` is not a column, but the field's default, if it has one.
`columns(Customer)` gives the stand-in too. Use it for a class that has a field named `c` with a default, because
its attribute `c` is then that default. Use it also to get one stand-in for several classes.

An object is found if its latest version meets the conditions. Conditions on the objects it references are tested
against their latest versions too. Latest means as of the `effective_time` and `entry_time` passed to `exec`, as for
reads. Deleted objects are not found, but a reference to a deleted object is still followed, as it is when reading.
The objects found are in no particular order, unless the query asks for one.

`order_by` puts the objects found in order of one or more fields. `limit` and `offset` then return some of them,
e.g. a page at a time:

```python
# The ten customers first by name, then the next ten
by_name = select(Customer).order_by(Customer.c.name)
store.exec(by_name.limit(10))
store.exec(by_name.limit(10).offset(10))
# Descending, and by the fields of the objects which fields hold
store.exec(
    select(Customer).order_by(Customer.c.address.country, col(Customer.c.name).desc())
)
# Or by a function, which may return several fields
store.exec(select(Customer).order_by(lambda c: (c.address.country, c.name)))
```

Note:
- A field is in ascending order unless it is given as `col(field).desc()`
- Objects with the same value of every field given are ordered by their ids, so the order is the same each time
  and pages never overlap. `limit` and `offset` without `order_by` go in order of id alone
- An object whose field is `None` comes last, unless the field is given as `col(field).nulls_first()`
- Text is ordered as the database orders it. PostgreSQL uses the database's collation, where SQLite and `duckdb`
  compare character codes, so the order of accented and mixed-case text can differ between stores
- A field that holds a collection cannot be ordered by, nor can one with no Arrow type, such as `int | str`. Both
  raise an `UnsupportedTypeError`. An embedded or referenced object is ordered by one of its fields, not by itself
- Objects of several classes are ordered together. A field that only some of the classes have is `None` for the
  others, and it must have the same type in each class that has it

A value compared with a field must be of the field's type, or something pydantic converts to it, as it converts
`"2026-01-02"` to a date. Otherwise a `TypeError` is raised. The value need not meet the field's constraints, such
as `Field(ge=0)`. A reference is compared with an object it may refer to, or with that object's id. Anything else
raises a `TypeError` too.

A field may hold an object of any of several classes: a `DiscriminatedUnion`, or a `Reference` to a union. Its
column has the fields of them all. A field that only some of the classes have is null for the others, and a field
with the same name must have the same type in each class. Objects of several classes can be selected in the same
way, and each object found meets the conditions:

```python
# pet: DiscriminatedUnion[Dog, Cat]
store.exec(select(Kennel).where(Kennel.c.pet.name == "Rex"))
store.exec(select(Dog, Cat).where(lambda animal: animal.name == "Rex"))
animal = columns(Dog, Cat)
store.exec(select(Dog, Cat).where(animal.name == "Rex"))
```

To type checkers, the stand-in is the class itself, and each field has its own type, not a column's. So they check
field names, including those of nested objects. But they take a condition to be a `bool`, and know none of a
column's methods. `col` casts a field or a condition to a column, e.g. `col(Customer.c.name).in_(names)` or
`~col(Address.c.town == "")`.

Type checkers also reject the fields of an object that may be `None`, e.g. one held as
`Reference[Customer] | None`, and a field that not every class of a union has. Use `typing.cast`, or disable the
check (pyright's `reportOptionalMemberAccess` and `reportAttributeAccessIssue`).

Queries are supported by `SQLStore` and by `FSStore`, for Parquet and JSON. Both build the same query, and
SQLAlchemy generates the SQL. Note:
- A query sees a field that was added after an object was written as null, although reading the object gives the
  field's default
- Only objects of the type itself are found, or followed by reference, not objects of its subclasses. Name each
  class that may be held, in a union
- A field that holds a collection has no fields to query by. Nor does a member of a `DiscriminatedUnion` that is not
  a class
- In `SQLStore`, embedded objects are stored as JSON. Of their fields, only strings (and string enums), integers,
  floats and booleans can be compared or ordered by
- In SQLite, a collection is compared as the text of its JSON, so a `dict` is equal only to one with its keys in the
  same order
- A field with no Arrow type, such as `int | str`, is stored as JSON by `SQLStore` and by an `FSStore` of JSON. It
  can be compared for being equal, one of several values, or `None`. Any other comparison raises an
  `UnsupportedTypeError`
- In an `FSStore` of JSON, `duckdb` reads each field compared from the JSON, as the type Parquet would hold it as.
  A duration, bytes, a tuple of given items, and a collection of anything but plain values cannot be compared, and
  raise an `UnsupportedTypeError`. Every file of the type is read in full, as JSON has no statistics to skip by

### Deleting
`Persistable.del_` (or `PersistableStore.delete`) marks objects as deleted, as of an optional `effective_time`. It
writes a new version of their persisted data with `_active=False`. Reads no longer find them, but their data is
kept. Reads as of earlier times still find them, and references to them still resolve. Writing a deleted object
again restores it, as does writing an object that references it.

```python
best_boy.del_(store)
Dog.read(store, name="Cerberus")  # Raises UnknownObjectError
best_boy.write(store)  # Restored
# Reads it, then deletes it: raises UnknownObjectError if not found
Dog.delete(store, name="Cerberus")
```

Deleting is checked for conflicts in the same way as writing. Objects that are not persisted, or are already
deleted, are ignored.

### Bitemporality
Each record has an `_effective_time`, when it takes effect, and an `_entry_time`, when it was written. Pass
`effective_time` to `write` (it defaults to the entry time), and `effective_time` and/or `entry_time` to the read
methods to read the latest version as of those times:

```python
# As we knew it on 1 January
Dog.read(store, name="Cerberus", entry_time=dt.datetime(2026, 1, 1, tzinfo=dt.UTC))
```

Each object read or written records both times of its persisted version, as `object_effective_time` and
`object_entry_time`.

`read_versions` gives every version of each object, as of the times, the latest first:

```python
dog_id = best_boy.object_id
for version in store.read_versions([dog_id])[dog_id]:
    # The object as that version had it, when it was written, and whether it deleted the object
    print(version._data, version._entry_time, version._active)
```

The objects a version references are their latest versions as of the times, as for any read.

A time given to a store must have a time zone, e.g. `tzinfo=dt.UTC`. One without raises a `TypeError`, as it would
mean a different moment to each store.

An object read as of an earlier `entry_time` is out of date if it has since been rewritten, so writing it back
raises a `WriteConflictError` (see [Overwriting](#overwriting)).

An object can also specify an `effective_time` while being written. This allows you to update an object as of a given
time but still allows you to see what would have been observed at the original time of writing, for example, if you
wish to back-date a change to an order.

### `UnionStore`
A `UnionStore` reads several stores as if they were one, e.g. our own store in front of a shared one that we cannot
change:

```python
union = UnionStore(local, central)
```

Writes and deletes go to the first store only (the front). When several stores hold the same object, reads and
queries return the copy nearest the front. Note:
- Deleting an object from the front makes the copy in a store behind visible again
- A query finds an object if any store's copy matches, but returns the copy nearest the front, which may not match
- A query with `order_by`, `limit` or `offset` is not supported yet, and raises a `NotImplementedError`. Each store
  would order and limit its own objects, not those of the union
- The objects an object references are read from the same store as it, not from elsewhere in the union

### Timelined objects
A `Timelined` object does not store its state. It stores a history of events, and its state is worked out by
applying them in order. A calendar's holidays or a deal's terms are examples.

Declare the state as a `TypedDict` with `total=False`, so that a change to part of the state can be written as the
same type. A `Timelined` object is only a `name`, a `str` or a `UUID`, which its events are found by. The object
itself is not stored, and is not a `Persistable`: everything known of it is in its events:

```python
from pyrsistable.events import Timelined


class CalendarState(TypedDict, total=False):
    holidays: dict[dt.date, str]


class Calendar(Timelined[CalendarState]): ...


xlon, funeral, boxing = (
    Calendar("XLON"),
    dt.date(2022, 9, 19),
    dt.date(2022, 12, 26),
)
theirs = xlon.timeline(central)
theirs.create(CalendarState(holidays={boxing: "Boxing Day"}))

# We expect a holiday that the central store does not have yet, so we add it to our own store
ours = xlon.timeline(UnionStore(local, central))
ours.amend(CalendarState(holidays={funeral: "State funeral"}))
ours.state()  # {"holidays": {boxing: "Boxing Day", funeral: "State funeral"}}
theirs.state()  # {"holidays": {boxing: "Boxing Day"}}: the central store knows nothing of ours

# The central store then adds the holiday itself. Theirs is the later event, so it wins
theirs.amend(CalendarState(holidays={funeral: "Bank Holiday for the State Funeral"}))
ours.state()["holidays"][funeral]  # "Bank Holiday for the State Funeral"
```

`timeline(store)` gives the object's timeline in that store. Events are only ever added, with these methods:
- `create` sets the whole state. Creating a timeline that already exists is an error unless you pass
  `restate=True`, which replaces the whole state
- `amend` changes part of the state. Nested dictionaries are merged, so an empty one changes nothing; pass
  `overlay=False` to replace each key given instead
- `remove` removes values, each given as the keys leading to it, e.g. `("holidays", funeral)`
- `delete` undoes an earlier event, as if it had never been written. Use it when a change was a mistake, rather
  than amending back, so that the history shows what really happened. A deletion can itself be deleted
- `cancel` marks the timeline as cancelled. Its state is unchanged, and the only change then allowed is deleting
  the cancellation
- `add` writes an event of a class of your own (see [Events of your own](#events-of-your-own))

Each method checks that the change is allowed (raising a `ValueError` if not), writes one event and returns it.
To read a timeline:
- `state()` is the current state
- `events()` is every event, and `active()` those that count towards the state, in the order they are applied
- `cancelled()` says whether it has been cancelled

Each takes an `effective_time` and an `entry_time` to read the timeline as of the past. They mean the same as when
reading any object from a store (see [Bitemporality](#bitemporality)):

```python
ours.state(effective_time=friday)  # Without the events that take effect after Friday
ours.state(entry_time=monday)  # As we knew it on Monday
```

The methods that add an event take an `effective_time` too, which defaults to the time the event is written. It only
decides which reads find the event. Events are always applied in the order they were written, so a backdated event
does not jump ahead of the events written before it. An event's two times are its `object_effective_time` and
`object_entry_time`.

An object can have several kinds of state, each with its own timeline. `timeline(store)` is the first one's, and
`timeline[PositionState](store)` picks another:

```python
class Deal(Timelined[DealState, PositionState, FeedState]): ...


deal.timeline[PositionState](
    store
).state()  # A PositionState, and type checkers know it
```

#### In a `UnionStore`
New events are written to the front store, and the events of every store are read. They make one timeline: the
events of every store are applied in the order they were written, by their entry times, so the latest event wins,
whichever store it is in. A change made later in a store behind ours wins over an earlier one of ours.

The writers of different stores have different clocks, so an event is given an entry time later than those of every
event its writer could see, even if the writer's clock is behind. An event is then never applied before an event it
was written after. Only events whose writers knew nothing of each other are put in order by their clocks alone, and
two with the same entry time go in the order of their stores, the store furthest back first.

An event's number is its place among the events of its timeline in its own store, so events of different stores may
have the same number.

#### Events of your own
An event is a class, and you can write your own: a subclass of `Event`, or of one of the library's events. Register
it with the `TypeRegistry`, and write it with `add`. It says what it does to the state in one or both of two ways:
- `effects()` gives the values it sets and removes. The store works out the state from these, as it does from the
  library's events
- `apply(state)` is a step in Python, for what depends on the state before it. It is given the state once the
  event's effects have been made. Such an event is run in Python each time the state is worked out

```python
from pyrsistable.events import Amended, Event


@dataclass(frozen=True, kw_only=True)
class Upsized(Event):
    """Increases the quantity by a share of itself, which depends on what the quantity was"""

    by: float

    def apply(self, state):
        return {**state, "quantity": state["quantity"] * (1 + self.by)}


class Valued(Amended):
    """An amendment, then a step of its own"""

    def apply(self, state):
        return {**state, "worth": state["price"] * state["quantity"]}


TypeRegistry().register("Upsized", Upsized)
TypeRegistry().register("Valued", Valued)

timeline.add(Upsized(by=0.1))
timeline.add(Valued(state={"price": 99.0}))
```

Make the event with its own fields alone. `add` returns it as it was written, with its timeline and its number.

Wherever what an event does can be said as values set and removed, say it with the library's events or with
`effects()`, so that the store does the work.

#### Views
A view sums one field of the records which a state holds in a dict, grouped by others of their fields. The store
works it out from the rows of the events, so neither the events nor the states are read. Declare it on the class,
with the query columns of the records' class (see [Querying](#querying)):

```python
from pyrsistable.view import View


class DealState(TypedDict, total=False):
    legs: dict[
        str, Leg
    ]  # Leg has book_to: Reference[Book], instrument: Reference[Instrument] and quantity: float


class Deal(Timelined[DealState]):
    positions = View(Leg.c.quantity, by=(Leg.c.instrument,))
    positions_by_book = View(Leg.c.quantity, by=(Leg.c.book_to, Leg.c.instrument))


deal.positions(store)  # {instrument: quantity}, of the one deal
Deal.positions_by_book(store)  # {book: {instrument: quantity}}, of every deal
Deal.positions(store, where=Leg.c.book_to == book)  # of the legs to one book
Deal.positions(store, effective_time=then)  # as of the past, as state() is
```

- Each field grouped by, and the field compared in `where`, must be one of the record's own and hold one value. A
  `Reference` groups by the object it references, read as of the same times
- A cancelled timeline counts for nothing. A timeline with an event that has an `apply` of its own is worked out in
  Python, then summed
- If more than one of the class's states holds a dict of the records, say which with `state=`
- In a `UnionStore`, each store leaves out the rows that cannot count, and the view is worked out over the rest by
  `duckdb`, in memory, as a state is

[examples/example-deal-events.py](examples/example-deal-events.py) shows a deal's positions, and those of every deal.

#### Changing a state
A state's `TypedDict` may change as a type may (see [Schema evolution](#schema-evolution)): keys may be added if they
are not required, but not removed, renamed or given another type. A store checks a state on its first write of it,
against the latest version of it written to any store of a union, and raises an `IncompatibleSchemaError` if it is
incompatible. A version that has been written before is an earlier version, not one with keys removed: it may still
write, and `state()` warns of the keys it lacks and leaves them out.

A key whose type Arrow has no type for, e.g. `int | str`, is compared by how its type is written, so any change to
that is incompatible. A change within a `TypedDict` that holds such a key is not seen.

#### How events are stored
Events are not stored as other objects are. Every event of every class goes into one table of events in each store,
named `_events`: a table in `SQLStore`, a folder of files in `FSStore`, a Delta table in `DeltaStore`. An event is
stored as rows:
- A first row for the event itself: its number, its class's registered name and its own fields
- Then a row for each value it sets or removes, with the path to the value, e.g. `terms/price/`

Each row names the timeline its event belongs to, by three things: the registered name of the object's class as
`timeline_type`, e.g. `Calendar`, the object's name as `timeline_name`, e.g. `XLON`, and the name of the state's
`TypedDict` as `state_type`. Nothing else is stored of a timeline or of its object. `FSStore` and `DeltaStore` keep
the events of each class apart, e.g. in `_events/timeline_type=Calendar`, and read only the class asked for.

The first row of each event also holds, as `state_schema`, a hash of the Arrow schema of its state's `TypedDict`. The
first event written under a version of the `TypedDict` has one more row, holding the schema itself, which is what a
later version is checked against (see [Changing a state](#changing-a-state)).

The store works out a state from those rows, by keeping the last row of each value. So `state()` reads the state,
not the events. In a `UnionStore`, another store's events may come between those of one store, so no store can work
out the state alone. Instead each store leaves out the rows that cannot count whatever comes between them, e.g. a
value set and then set again, and the rows left of every store are put in order and worked out together by
`duckdb`, in memory. Only these events are read and applied in Python: those that delete another or cancel their
timeline, and those with an `apply` of their own. In a `UnionStore`, every event of a timeline that has one with an
`apply` of its own is read, as its step needs the state just before it.

Each event holds those three as its `timeline`. A `Created` or `Amended` holds the state it gave, or the part of
one, as its `state`, in JSON form.

Another object may hold a `Reference` to a `Timelined` object, as to anything which is a `Referent`, i.e. has an
`object_id`. What is stored of it is that id, which is its class's registered name and its name, e.g. `Calendar/XLON`,
and the object is made again from that when read. A query may compare such a reference with an object, but cannot
ask for the object's fields, as none are stored.

A state may hold a `Reference` too, e.g. `book: Reference[Book]`. An event then stores the object's id, as any
object does, and the object itself is written with the event. A new version of it is written only if it has changed.
`state()` reads the objects the state references as of the same times as the state. So a change to a book shows in
the state of every deal that references it, but not in a state read as of before the change.

[examples/example-calendar-events.py](examples/example-calendar-events.py) shows a calendar with local overrides,
and [examples/example-deal-events.py](examples/example-deal-events.py) a deal with terms, positions and feeds.

Note:
- Timelines need SQLAlchemy, as queries do (see [Querying](#querying))
- An event is read through its timeline. A store does not read, query or delete one as it does other objects
- A `Timelined` object has no `read`, `write` or `delete`, as it is not a `Persistable`, and a store given one to
  write raises a `TypeError`
- Two writers cannot add events to a timeline at the same moment: the second gets a `WriteConflictError` (see
  [Overwriting](#overwriting)), as a timeline has one event of each number. `SQLStore` and `DeltaStore` guarantee
  this. `FSStore` only catches it if the first write has finished before the second is checked
- A name cannot contain a `/`. A subclass may declare `name: UUID`, and an object made again from a reference then
  has a `UUID` as its name
- `compact()` puts the events of each timeline together, so that reading one timeline skips most of a file
- Setting a key to `None` is the same as leaving it out
- A key that the `TypedDict` does not declare is rejected
- Type checkers treat every key of a `total=False` state as possibly missing, so read them with `get`
- A timeline is found by the name of its state's `TypedDict`, an event's class by its registered name (the
  library's are `EventCreated` etc.), and an object's events by its own class's registered name, so renaming any of
  them loses track of the events
- `state()` raises if the events do not add up to a valid state, e.g. a state with a required key and no events

### Schema evolution
Fields may be added to a type if they have defaults. The defaults apply when reading objects written before the
fields were added. Changing a field's type is not supported, nor is removing (or renaming) a field. Writing a type
that lacks a field which its persisted objects hold raises an `IncompatibleSchemaError`, unless no objects of the
type are persisted.

A process that has not been upgraded yet may still have an older definition of a type. If that definition matches a
schema the type was written with before, it is treated as an earlier version of the type, not as one with fields
removed:

- It reads objects written by a later version, without the fields it lacks. For Parquet it warns. For JSON, a type
  that forbids extra fields (pydantic's `extra="forbid"`) raises its `ValidationError`
- It may write, but not over a version that holds fields it lacks, as they would be lost. That raises an
  `IncompatibleSchemaError` too

`FSStore` makes these checks on its first write of a type. It records each schema a type is written with in a file
named like the data files, in the type's directory: its Arrow schema as a `.parquetschema` file for Parquet, and its
JSON schema as a `.jsonschema` file for JSON. If the type's schema is the latest one recorded, or one recorded
earlier, there is nothing to check. Otherwise the store:

- Reads, with the type, the latest object written under each recorded schema, and the latest written before any
  schema was recorded
- For Parquet, compares the type's schema with that of each persisted file
- Raises an `IncompatibleSchemaError` if any of these is incompatible, and otherwise records the new schema

For Parquet, a change which leaves the type's records as they were, e.g. to a docstring or to a constraint such as
`Field(ge=0)`, is not a new schema. For JSON it is, which does no harm: the check finds nothing, and the schema is
recorded again.

As the check reads one object per schema, it may miss an incompatibility in a field that happens to be empty (e.g.
`None`) in that object. For JSON, which has no file schema to compare, it may also miss a removed field. Validation
of JSON is lax, so some type changes, e.g. from `int` to `float`, are compatible.

An earlier version of a type must not write over a version that holds fields it lacks. For Parquet, this is checked
on every write, from the file that holds the version. For JSON and `SQLStore`, it is checked only if the type was
found to be an earlier version on the store's first write of it. So a store that first wrote the type before the
later version did will not catch it.

Reading objects with a type whose field types have changed, before any write has checked it, raises too. For
Parquet it is an `IncompatibleSchemaError` that names the changed fields of the file. For JSON it is pydantic's
`ValidationError`.

### JSON
Records are written as a JSON array. `bytes` are base64-encoded. JSON has no NaN or infinities, so writing a `float`
that holds one raises a `ValueError`. So does writing a `dict` with composite keys, e.g. tuples, which JSON keys
cannot represent.

### Parquet
>`ArrowConverter` (in `pyrsistable.arrow`) can be used standalone: it does not depend on `Persistable` behaviour
>and can be extended with user-defined custom behaviour. `persistable_arrow_converter()` returns one extended to handle
>`Reference` and `DiscriminatedUnion` (see [Custom types](#custom-types))

The Parquet schema is generated from the type hints, with:

- Plain `datetime`s stored as UTC timestamps, keeping their instant: writing a naive value raises a `ValueError`.
  Use pydantic's `NaiveDatetime` for a timestamp without a time zone (or `AwareDatetime` to validate as aware)
- `time`s as `time64`, which has no time zone: writing a time zone aware value raises a `ValueError`
- `Decimal`s as `decimal128`, with the precision and scale from pydantic's `max_digits`/`decimal_places`
  if given, else (38, 18). `max_digits` without `decimal_places` raises `UnsupportedTypeError`, as it has no fixed scale
- `Enum` and `Literal` stored as their values, which must be of one type
- `list`, `set`, `frozenset` and `tuple[T, ...]` as lists, whose items must be of one type. The items of a set are
  stored in ascending order
- A `tuple` with a fixed number of items, e.g. `tuple[int, str]`, as a struct with a field for each item, named by
  its position. Its items may therefore differ in type
- `dict`, and pydantic-addons' `frozendict`, as maps, in ascending order of key. Keys must be scalar: composite
  ones, e.g. tuples, raise `UnsupportedTypeError`
- A `TypedDict` as a struct with a field for each key, like a dataclass. A key that is left out is stored as
  null, so it is read back as `None`
- `UUID` as strings
- `Reference` as the referenced object's `object_id`
- `DiscriminatedUnion` as a struct of a nullable field per member, named by its type specifier

Parquet has no union type: other than `T | None`, unions must be a `Reference` (of `Persistable`) or a
`DiscriminatedUnion`. Unsupported types raise `UnsupportedTypeError`.

Where [dataclass-native](https://github.com/nickyoung-github/dataclass-native) has the same type, it uses the same
Arrow type, with three exceptions: it stores an `Enum` by name, a `UUID` as 16 bytes and a `Decimal` with 18 digits.

#### Custom types
- `add_type(typ, arrow_type, to_arrow=None)`: store `typ` (and its subclasses) as `arrow_type`, with `to_arrow`
  converting values pyarrow does not accept
- `add_struct(fields)`: `fields(typ)` returns the `{name: type hint}` of the struct-like types it handles, else `None`
  (e.g. for attrs classes or msgspec Structs)
- `add_handler(handler)`: `handler(converter, hint, metadata)` returns the Arrow type for the type hints (and their
  `Annotated` metadata) it handles, else `None`

Those added most recently take precedence. `persistable_arrow_converter()` returns a converter that already handles
`Reference` and `DiscriminatedUnion`. Extend it and pass it to `FSStore`:

```python
from ipaddress import IPv4Address

import pyarrow as pa
from pyrsistable import FSStore, persistable_arrow_converter

converter = persistable_arrow_converter()
converter.add_type(IPv4Address, pa.string(), str)
store = FSStore("file:///users/hades/ObjectStore", arrow_converter=converter)
```

Note this covers the Parquet schema only: pydantic must also be able to validate and serialise the type.

#### Classes which hold their own objects in Arrow
A class may convert its own objects to Arrow tables, and make them from those tables, by having the methods of
[pydantic-addons](https://github.com/nickyoung-github/pydantic-addons)' `HeldInArrow`. The `@native` classes of
[dataclass-native](https://github.com/nickyoung-github/dataclass-native) have them (`pyrsistable[native]`
installs it). For such a class, `FSStore` (for Parquet) and `DeltaStore` ask the class itself for the data of its
records, and for its objects, instead of using pydantic. The store converts between how the class holds each column
and how the column is stored, which is as described above. This is faster (see [Performance](#performance)).

- There is nothing to set. A class that has the methods is stored with them, and any other class with pydantic
- What is stored is the same either way, so each can read what the other wrote, and queries work as for any class
- Its objects are not validated by pydantic when they are read
- Some classes that have the methods are still stored with pydantic:
  - One that holds a `Reference` to any of several classes
  - One that holds a `Reference` inside an embedded class
  - One that holds a `Reference` in any form other than alone, optional, in a `tuple[T, ...]`, or as the values of a
    `Mapping` or a `frozendict`
  - One with a column held in a way that the store does not understand
- The JSON format and `SQLStore` store every class with pydantic

### SQL
`SQLStore` (in `pyrsistable.sql_store`: install `pyrsistable[sql]`) stores objects in a SQL database, using
SQLAlchemy, and Alembic to add columns. It is tested with SQLite and PostgreSQL.

```python
from pyrsistable.sql_store import SQLStore
from sqlalchemy import create_engine

# Optionally, in a database schema of its own
store = SQLStore(
    create_engine("postgresql+psycopg://hades@localhost/underworld"), schema="objects"
)
```

- Each type has a table, created on its first write. It is named by the type's registered name, shortened with a
  hash if the name is too long for the database. A registered name of more than 126 characters raises a
  `ValueError`, as the ids of the type's objects would be too long to be keys
- The table's columns are the record fields, a column for each field of the type, and `_nulls`, which lists the
  fields that are `None`. Its primary key is `_object_id` and `_entry_time`
- Column types come from the fields' Arrow types, as for Parquet, and `SQLStore` also takes an `arrow_converter`.
  Nested values (structs, collections and `DiscriminatedUnion`) are stored as JSON (JSONB in PostgreSQL)
- A field whose type has no Arrow type, e.g. a union other than `T | None`, is stored as JSON too. Giving it an
  Arrow type later (e.g. with `add_type`) changes its column's type, which is an incompatible change
- Records are read as JSON. So, as for the JSON format, writing a `float` that holds NaN or an infinity, or a `dict`
  with composite keys, raises a `ValueError`
- Writes are atomic: each is one transaction
- A `_latest_versions` table holds each object's latest version, and is updated by compare-and-set. So a write that
  conflicts with a concurrent one raises `WriteConflictError` and writes nothing
- A write that began before a concurrent write of the same objects raises it too, even when forcing an overwrite,
  because its entry time is earlier. Entry times come from the writers' clocks, so keep them synchronised
- A query looks up each object's latest version by its key: in `_latest_versions` as of now, and in the table's
  primary key as of an earlier time. So a query that matches few objects stays quick as a table grows, if the
  database has an index for its conditions. `SQLStore` creates no indexes on fields, so add the ones your queries
  need. In PostgreSQL, an index for a descending `order_by` must be created `DESC NULLS LAST`, as a query puts
  nulls last

`SQLStore` checks a type's schema on its first write of it, as `FSStore` does (see
[Schema evolution](#schema-evolution)). Schemas are recorded in a `_schemas` table. If the type's JSON schema is
the latest one recorded, or one recorded earlier, there is nothing to check. Otherwise the store:

- Compares the column types with the table's, and raises an `IncompatibleSchemaError` if any has changed, or if
  the table has a column for a field the type lacks
- Reads the type's latest object with the type
- Adds columns for the added fields and records the schema

Rows written before a field was added hold NULL in its column. NULL reads as the field's default, unless the field
is listed in the row's `_nulls`. Changes within JSON columns are checked only by reading the latest object.

### Delta
`DeltaStore` (in `pyrsistable.delta_store`: install `pyrsistable[delta]`) is an `FSStore` of Parquet whose files are
those of [Delta Lake](https://delta.io) tables, written with [delta-rs](https://delta-io.github.io/delta-rs/). It is
tested on a local file system and on S3.

```python
from pyrsistable.delta_store import DeltaStore

store = DeltaStore("file:///users/hades/ObjectStore")
store.compact()  # e.g. nightly
```

- Each type has a table for each schema it has been written with. The tables are in the type's directory, each
  named by a hash of its schema, which is recorded beside it in an `.arrowschema` file
- So a type whose schema has changed is written to a new table. Objects written before a field was added stay in a
  table without that field, and read as its default, however their files have since been merged
- Schema changes are checked as `FSStore` checks them
- `compact()` merges the files of each table into one, which is faster to read. `vacuum()` deletes the files that
  were merged, once they are older than `retention_hours`. The default is Delta's own, a week, because the files
  may still be being read
- Delta has no type for a `time` or a `timedelta`. They are stored as their microseconds, and querying by one raises
  an `UnsupportedTypeError`
- A write makes one commit to the table of each type written, in the order in which `FSStore` writes files. It is
  atomic for each type, but not across several types
- Before each commit, the latest versions of its objects are checked across the type's tables. If the table has
  changed since that check, the commit is refused and the check is made again
- So a write that conflicts with a concurrent one raises `WriteConflictError`. So does a write that began before a
  concurrent write of the same objects, even when forcing an overwrite, because its entry time is earlier. Entry
  times come from the writers' clocks, so keep them synchronised
- One conflict is not detected: concurrent writes of an object by writers that have different versions of its
  type, because each commits to its own schema's table. The write with the later entry time is then the latest
  version
- `storage_options` are passed to delta-rs, e.g. the credentials of an object store. delta-rs does not use fsspec,
  so each of the two needs the credentials. On S3, delta-rs also takes credentials from the environment, but it
  does not take the region from a profile, so set `AWS_REGION`
- On S3, concurrent writers need nothing else to be set up, such as a table of locks. delta-rs 1.7 commits only if
  no other writer has committed since it read the table. This was tested with six processes
- Tables are read on the assumption that `DeltaStore` wrote them. Their files are taken from the Delta log and read
  as `FSStore` reads its own. A table that another writer has changed to use features of Delta which change how
  files are read, e.g. deletion vectors or column mapping, would not be read correctly
- A table may be registered with another engine, and written to by it, as long as it uses no such feature. This was
  tested with Databricks, as an external table of Unity Catalog. Its `OPTIMIZE`, `DELETE` and `UPDATE` left tables
  that were read and written to here as before. Databricks writes times without their zone, and they are read as
  UTC. The table of events was tested too: Databricks read it, worked out states from it with the statements a
  store uses, and added an event to it, which a store and a `UnionStore` then read in its place

## Where it has been tested

| Store | Where | How |
|---|---|---|
| `FSStore`, JSON and Parquet | A local disk, on Linux and Windows | Every test, on each change |
| | A local disk, on macOS | Every test, by hand |
| | S3 | The tests which every store shares, and the measurements of [Performance](#performance), by hand |
| | SharePoint: a site's document library | The tests which every store shares, and the measurements of Performance, by hand, at a `sharepoint://` address |
| | OneDrive, business and personal | The measurements of Performance, by hand, at a `sharepoint://` address |
| `DeltaStore` | A local disk, on Linux and Windows | Every test, on each change |
| | S3 | The tests which every store shares, by hand |
| | Databricks | Tables, and the table of events, registered as external tables of Unity Catalog, and written to by it, by hand |
| `SQLStore` | SQLite | Every test, on each change |
| | PostgreSQL 16 | Every test of `SQLStore`, and the measurements of Performance, by hand |

The SharePoint site and the OneDrive for business were those of a trial Microsoft 365 tenant.

## Performance

The table shows a store writing and reading 2,000 trades, each of which refers to one of 50 parties. A trade has
seven fields: an id, a reference to its party, an enum, a float, an int, a date and an optional string. Four things
are measured:

- **Plain dataclasses**, which a store reads and writes with pydantic
- **pydantic models** (`BaseModel`) with the same fields
- **[`@native`][native] classes** of dataclass-native with the same fields,
  built for C++. For Parquet, the store asks these classes for their own Arrow tables (see
  [Classes which hold their own objects in Arrow](#classes-which-hold-their-own-objects-in-arrow))
- **dataclass-native raw, without pyrsistable**. The same objects are written to Parquet files, or to a file of
  JSON lines, and read back. Nothing works out object ids, keeps versions, checks for conflicts or answers queries,
  so this shows what a store adds

Each time is the least of several runs, in milliseconds, with pyrsistable 2.1, Python 3.13, duckdb 2.0 and
pyarrow 26 on an Apple M1 laptop in London. The stores that are read hold one file for each type, as they do after
`compact()`. Where the store is, and how long one small request to it takes (the middle of 25):

| Where | The store | One request |
|---|---|---:|
| Local | `FSStore` on the laptop's own disk | |
| S3 | `FSStore` in a bucket in London | 21 ms |
| SharePoint | `FSStore` at a `sharepoint://` address, in a site's document library | 119 ms |
| OneDrive, business | `FSStore` at a `sharepoint://` address, in a OneDrive of the same tenant | 109 ms |
| OneDrive, personal | `FSStore` at a `sharepoint://` address, in a personal OneDrive | 560 ms |
| SQLite | `SQLStore`, in a file on the laptop's own disk | |
| PostgreSQL | `SQLStore`, in PostgreSQL 16 on the laptop itself | 0.1 ms |

SQLite and PostgreSQL were both run locally, so their times include none on a network. The times on SharePoint and
the OneDrive for business are the least of three runs, and those on the personal OneDrive of two.

| Milliseconds to | JSON, local | Parquet, local | JSON, S3 | Parquet, S3 | JSON, SharePoint | Parquet, SharePoint | JSON, OneDrive, business | Parquet, OneDrive, business | JSON, OneDrive, personal | Parquet, OneDrive, personal | SQLite | PostgreSQL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Plain dataclasses** | | | | | | | | | | | | |
| Write 2,000 new trades and their parties | 45 | 37 | 1,318 | 620 | 3,769 | 2,999 | 3,583 | 2,495 | 8,278 | 6,754 | 82 | 113 |
| Write them again, unchanged | 75 | 46 | 204 | 170 | 786 | 664 | 649 | 614 | 1,760 | 1,605 | 88 | 114 |
| Read the 2,000 trades by id | 26 | 26 | 164 | 150 | 658 | 593 | 546 | 600 | 1,717 | 1,596 | 51 | 75 |
| Read one trade by id | 7 | 5 | 137 | 112 | 598 | 525 | 595 | 527 | 1,711 | 1,924 | 0.7 | 3 |
| Query for 50 of the trades by a field | | 11 | | 259 | | 1,026 | | 963 | | 3,012 | 7 | 13 |
| **pydantic models** | | | | | | | | | | | | |
| Write 2,000 new trades and their parties | 46 | 40 | 1,338 | 619 | 3,954 | 3,021 | 2,855 | 2,334 | 9,485 | 6,666 | 81 | 113 |
| Write them again, unchanged | 82 | 50 | 203 | 175 | 2,077 | 853 | 622 | 625 | 2,319 | 2,037 | 91 | 96 |
| Read the 2,000 trades by id | 27 | 26 | 139 | 148 | 686 | 709 | 567 | 580 | 1,642 | 2,044 | 52 | 74 |
| Read one trade by id | 6 | 5 | 121 | 120 | 632 | 620 | 532 | 552 | 1,398 | 1,934 | 0.7 | 2 |
| Query for 50 of the trades by a field | | 11 | | 254 | | 1,149 | | 976 | | 2,739 | 7 | 12 |
| **[`@native`][native] classes** | | | | | | | | | | | | |
| Write 2,000 new trades and their parties | 44 | 32 | 1,346 | 608 | 3,062 | 2,848 | 2,910 | 2,956 | 8,783 | 7,267 | 84 | 119 |
| Write them again, unchanged | 84 | 37 | 209 | 169 | 750 | 695 | 716 | 654 | 2,063 | 2,080 | 97 | 119 |
| Read the 2,000 trades by id | 26 | 21 | 142 | 157 | 690 | 660 | 563 | 549 | 1,666 | 1,766 | 52 | 67 |
| Read one trade by id | 7 | 5 | 122 | 142 | 607 | 622 | 501 | 579 | 1,715 | 1,771 | 0.7 | 2 |
| Query for 50 of the trades by a field | | 10 | | 257 | | 1,172 | | 1,033 | | 3,592 | 7 | 11 |
| **dataclass-native raw, without pyrsistable** | | | | | | | | | | | | |
| Write the 2,000 trades and their parties | 4 | 1 | 240 | 162 | 412 | 1,480 | 470 | 1,506 | 879 | 4,240 | | |
| Read them back | 5 | 1 | 122 | 483 | 218 | 1,379 | 215 | 1,790 | 475 | 6,079 | | |

What the numbers say:

- On a local disk, storage is a small part of the time. dataclass-native raw writes the trades to Parquet in
  about 1 ms. The rest of a store's 30 to 50 ms goes on working out ids, checking versions, validating with pydantic
  and converting to and from Arrow
- pydantic models take much the same time as plain dataclasses, as a store reads and writes both with pydantic
- In Parquet, `@native` classes are written, and read in bulk, 15 to 20% faster than plain dataclasses. In JSON they
  are stored with pydantic like any other class, so nothing is gained
- Away from the laptop, almost all of the time is the network's. Every read or write makes a handful of requests,
  whatever its size, so reading one trade takes about as long as reading 2,000. The time follows that of a request:
  about 0.1 seconds to read on S3, 0.6 on SharePoint and a OneDrive for business, and 1.7 on a personal OneDrive. The
  differences between the kinds of class there are within the noise
- A write also uploads its files, and the JSON file of the trades is 1.5 MB where the Parquet file is 0.3 MB, which
  is why JSON takes longer to write
- dataclass-native raw is slower than the store to read Parquet from S3, SharePoint and OneDrive. There, pyarrow read
  the files through fsspec, where a store has duckdb read them itself
- `SQLStore` reads one object fastest, as it looks it up by its key, where `FSStore` lists a folder and has duckdb
  scan a file. It takes two to three times as long as `FSStore` to write or read all 2,000 on the same machine

Three more things were measured separately, and matter more than the choice of format:

- **The number of files.** Each write adds a file for each type, and reads slow down as files build up. After 300
  separate writes to a local Parquet store, reading one trade took 44 ms. After `compact()` it took 5 ms. On S3,
  after 40 writes, it took 265 ms before and 130 ms after
- **How the files are reached.** duckdb reads local files, S3 and SharePoint itself. It reads any other file system
  through fsspec, and then asks about each file many times, which is slow wherever a request is slow. Reading 8
  small Parquet files from S3 took 62 ms with duckdb's own reader and about a second through fsspec. On the personal
  OneDrive, through an fsspec driver for Microsoft Graph in place of duckdb's extension, every step in the table
  took between 8 and 61 seconds: reading one trade from Parquet took 32 seconds, where it now takes under 2
- **How fast requests are made.** SharePoint refuses requests which come too fast, with an HTTP 429 that says how
  long to wait. Removing 60 files drew none, even 16 at once. Writing 450 files 8 at once and then removing them 8
  at once, about 2,300 requests in under two minutes, drew 36. The extension waited each out, the longest for 47
  seconds. In an earlier run of the same, one request was refused five times running and failed, which is what
  pyrsistable's own wait is for. A store makes its own requests one at a time

SharePoint and a OneDrive for business answer in about a tenth of a second, which makes a store there usable. A
personal OneDrive takes about half a second to answer each request, so everything there is two to three times
slower. Based on the timings so far, a personal OneDrive does not look like a good candidate for hosting an object
store.

Dataclasses, pydantic models and dataclass-native classes have very similar performance profiles when persisting,
which is completely expected. Which to use is very much down to user preference.

## Viewing persistable objects

A store can be browsed in a web browser. The viewer shows a table for each type, with each object as it currently
is, the history of an object's versions, and the events of a `Timelined` object. Double-click a reference to go to
the object it refers to.

It has two parts. The service is part of `pyrsistable`, and answers what a viewer asks of a store. The app runs in
the web browser, and asks it.

You can write your own viewer, or integrate it into your own apps, by using `Explorer` (in
`pyrsistable.explorer_model`), which is everything the viewer asks of a store. `StoreExplorer` (in
`pyrsistable.explorer`) answers it from a store, for Python to call directly. The service answers it over HTTP,
and describes its requests at `/docs`.

### Trying it
[examples/example-viewer.py](examples/example-viewer.py) makes a store of sample objects, starts the service and
opens the viewer on it. From the repository's root:

```
uv run --extra test python examples/example-viewer.py
```

It builds the app first if need be, which needs npm.

### The service
Install `pyrsistable[viewer]` and run the service from a script that has imported your classes:

```python
from pyrsistable.explorer_service import serve

serve(store)  # At http://127.0.0.1:8000, until interrupted
```

By default it can only be reached from the computer it runs on: `serve` takes a `host` and a `port`. It describes
its requests at `/docs`.

Note:
- The service reads through the store, so it needs the classes of the objects to be registered
- Every registered type is listed, whether or not the store has objects of it
- Each page of a table is made by reading every object of the type, so it suits thousands of objects, not millions
- It only reads. Deleted objects are not listed, though their history can be seen

### The app
The app itself is in [viewer](viewer) (see its README to build and run it). It is not in the package installed from
PyPI, so it is built from this repository. In `viewer`, `npm install` then `npm run build` writes it to `viewer/dist`,
which the service serves from its own address:

```python
from pathlib import Path

serve(store, viewer=Path("viewer/dist"))
```

[native]: https://pypi.org/project/dataclass-native/
