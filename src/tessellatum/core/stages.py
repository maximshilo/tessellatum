"""The steps a page is made in, each with its result's key derived from what it is made of.

A ``Stage`` is a named step of making a page (see ``pipeline``). Its result, a ``Result``, carries a key that says
what the result was made of: the stage's name, the keys of the results it was given, the values it was given (each
small and hashable: a size, a flag, a setting), and the settings fields it declares it reads. A cached stage's result
is kept in the stage cache under that key, so it is made again exactly when one of those changes, and a result made of
it has a key that holds it in turn. No key is written by hand, so none can leave out something its result depends on.

A stage's step is a function given only those: the results' values, the values, and for each settings object it
reads (``params``, ``handling``, ``style``), a guarded copy of it that answers for the fields the stage declares and
raises ``UndeclaredRead`` for any other. So a stage can't read a setting its key doesn't hold, by construction; the
guard holds in every run, not only in tests, and costs an attribute check per read.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar

T = TypeVar("T")


class UndeclaredRead(AttributeError):
    """A stage's step read a settings field the stage doesn't declare (see ``Stage.reads``)."""


class Cache(Protocol):
    def get_or_compute(self, image: Any, key: Hashable, compute: Callable[[], T]) -> T: ...


@dataclass(frozen=True)
class Result(Generic[T]):
    """A stage's result: its ``value``, and the ``key`` saying what it was made of (see ``Stage.run``)."""

    value: T
    key: Hashable


@dataclass(frozen=True)
class Stage:
    """A named step of making a page.

    ``step`` makes its result: called with the values of the results it is given, in order (None for a result not
    made), then as keywords the values it is given, and a guarded copy of each settings object it reads (see the
    module). ``reads`` are the settings fields it reads, each ``owner.field`` (``"params.num_colors"``); ``cached``
    says whether its result is kept in the stage cache, or made every time it is asked for (a cheap step, still keyed,
    so that what is made of it is kept right). A ``cancellable`` step is also given ``check_cancelled``, which it calls
    between its parts and which raises to stop it: never part of the key, since it changes whether a result is made,
    not what it is.
    """

    name: str
    step: Callable[..., Any]
    reads: frozenset[str] = frozenset()
    cached: bool = True
    cancellable: bool = False

    def __post_init__(self) -> None:
        reads = frozenset(self.reads)
        for read in reads:
            owner, _, name = read.partition(".")
            if not owner or not name or "." in name:
                raise ValueError(f"a stage reads settings fields as 'owner.field', not {read!r}")
        object.__setattr__(self, "reads", reads)

    def run(
        self,
        cache: Cache,
        image: Any,
        *inputs: Result | Lazy | None,
        settings: Mapping[str, Any] | None = None,
        check_cancelled: Callable[[], None] | None = None,
        **values: Hashable,
    ) -> Result:
        """This stage's result for ``image`` (the picture it is made of, which the cache's entries belong to), made of
        ``inputs`` (each another stage's result, a ``Lazy`` one, or None for one not made), ``values`` and the fields
        of ``settings`` (owner name to settings object) it reads; from ``cache``, if it is cached and was made of all
        these before. ``check_cancelled`` is passed to a cancellable step."""
        key, make = self._prepare(inputs, settings, values, check_cancelled)
        return Result(cache.get_or_compute(image, key, make) if self.cached else make(), key)

    def lazy(
        self,
        cache: Cache,
        image: Any,
        *inputs: Result | Lazy | None,
        settings: Mapping[str, Any] | None = None,
        **values: Hashable,
    ) -> Lazy:
        """This stage's result as ``run`` would give it, made (or taken from the cache) only when called for."""
        key, make = self._prepare(inputs, settings, values)
        return Lazy(key, lambda: cache.get_or_compute(image, key, make) if self.cached else make(),
                    lambda value: cache.get_or_compute(image, key, lambda: value) if self.cached else value)

    def given(
        self, value: T, *inputs: Result | Lazy | None, settings: Mapping[str, Any] | None = None, **values: Hashable
    ) -> Result[T]:
        """``value`` as this stage's result made of ``inputs``, ``values`` and ``settings``: one the caller holds
        already, made by this stage (or by what makes the same), keyed as ``run`` would key it, without the cache."""
        return Result(value, self._prepare(inputs, settings, values)[0])

    def _prepare(
        self, inputs: tuple, settings: Mapping[str, Any] | None, values: dict[str, Hashable],
        check_cancelled: Callable[[], None] | None = None,
    ) -> tuple[Hashable, Callable[[], Any]]:
        if check_cancelled is not None and not self.cancellable:
            raise TypeError(f"stage {self.name!r} isn't cancellable")
        cancel = {"check_cancelled": check_cancelled or _never_cancelled} if self.cancellable else {}
        for result in inputs:
            if result is not None and not isinstance(result, (Result, Lazy)):
                raise TypeError(f"stage {self.name!r} is given a {type(result).__name__}, not a stage's result")
        owners = _fields_by_owner(self.reads)
        missing = sorted(set(owners) - set(settings or {}))
        if missing:
            raise ValueError(f"stage {self.name!r} reads {', '.join(missing)}, which it isn't given")
        for owner, names in owners.items():
            unknown = sorted(names - _field_names(type(settings[owner])))
            if unknown:
                raise ValueError(f"stage {self.name!r} reads {owner}.{unknown[0]}, which isn't a field of it")
        read_values = tuple(
            (read, getattr(settings[owner], name))
            for read in sorted(self.reads)
            for owner, name in [read.split(".")]
        )
        key = (
            self.name,
            tuple(None if result is None else result.key for result in inputs),
            tuple(sorted(values.items())),
            read_values,
        )

        def make() -> Any:
            guarded = {owner: guarded_copy(settings[owner], names, self.name) for owner, names in owners.items()}
            given = (result.value if isinstance(result, Result) else result for result in inputs)
            return self.step(*given, **values, **guarded, **cancel)

        return key, make


def _never_cancelled() -> None:
    pass


class Lazy(Generic[T]):
    """A stage's result not made yet (see ``Stage.lazy``): its ``key``, known already, and its value, made or taken
    from the cache when it is called for. A stage given one is given it as it is, to call for its value only if it
    needs it, or to ``keep`` a value it made another way (as the stage that makes it would) under its key."""

    _NOT_MADE = object()

    def __init__(self, key: Hashable, make: Callable[[], T], keep: Callable[[T], T]) -> None:
        self.key = key
        self._make = make
        self._keep = keep
        self._value: object = Lazy._NOT_MADE

    def __call__(self) -> T:
        """The value: made, or taken from the cache, the first time; the same one after that."""
        if self._value is Lazy._NOT_MADE:
            self._value = self._make()
        return self._value  # type: ignore[return-value]

    def keep(self, value: T) -> T:
        """The value kept under this result's key: ``value``, unless the cache already has one, which is returned."""
        if self._value is Lazy._NOT_MADE:
            self._value = self._keep(value)
        return self._value  # type: ignore[return-value]


def _fields_by_owner(reads: frozenset[str]) -> dict[str, frozenset[str]]:
    owners: dict[str, set[str]] = {}
    for read in reads:
        owner, name = read.split(".")
        owners.setdefault(owner, set()).add(name)
    return {owner: frozenset(names) for owner, names in owners.items()}


def _field_names(cls: type) -> frozenset[str]:
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"a stage reads fields of a dataclass, not of a {cls.__name__}")
    return frozenset(field.name for field in dataclasses.fields(cls))


_GUARDED_TYPES: dict[type, type] = {}


def guarded_copy(settings: Any, allowed: frozenset[str], stage: str) -> Any:
    """A copy of ``settings`` (a dataclass) that answers for its fields in ``allowed`` and raises ``UndeclaredRead``
    for its other fields, naming ``stage``. Its methods and properties work, through the fields they read. It is an
    instance of a subclass of ``settings``' type, so ``isinstance`` holds."""
    cls = type(settings)
    fields = _field_names(cls)
    kind = _GUARDED_TYPES.get(cls)
    if kind is None:

        def __getattribute__(self, name: str) -> Any:
            if name in fields and name not in object.__getattribute__(self, "_stage_allowed"):
                raise UndeclaredRead(
                    f"stage {object.__getattribute__(self, '_stage_name')!r} reads {cls.__name__}.{name}, which it "
                    "doesn't declare"
                )
            return object.__getattribute__(self, name)

        kind = type(f"Guarded{cls.__name__}", (cls,), {"__getattribute__": __getattribute__, "__module__": __name__})
        _GUARDED_TYPES[cls] = kind
    copy = object.__new__(kind)
    copy.__dict__.update(vars(settings))
    object.__setattr__(copy, "_stage_allowed", allowed)
    object.__setattr__(copy, "_stage_name", stage)
    return copy
