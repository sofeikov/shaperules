"""A library's element types under the names `shaperules.dtypes` gives NumPy's, read from its tables.

`Library.dtypes` is one of these. numty reads `DTYPE_INFO`,
`WEAK_DEFAULT` and the `promote` functions of `shaperules.dtypes`, which
stay NumPy's; the same names here answer for the library. Nothing is
written by hand: each answer is a cell of the library's `ElementTypes`,
and the promotion of several types is the promotion of two folded, in
the order the library folds them.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

from .codes import NAMES

if TYPE_CHECKING:
    from .records import ElementTypes

KIND_ORDER = "cfiub"
"""The kinds from the highest, the order a kind-ordered fold takes the types in."""

PYTHON_TYPES: tuple[type, ...] = (bool, int, float, complex)
"""The Python numbers, in the order a weak table lists them."""


def read_name(dtype: object) -> str | type | None:
    """What a caller wrote for an element type: a name, a Python number type, or None.

    A name with a leading `numpy.`, a NumPy dtype or scalar type, or
    anything with a string `name`, reads as that name, `bool_` as `bool`.
    Python's `bool` reads as `"bool"`, and `int`, `float` and `complex` as
    themselves. Whether the library has the type is not asked here.
    """
    if dtype is bool:
        return "bool"
    if dtype is int or dtype is float or dtype is complex:
        assert isinstance(dtype, type)
        return dtype
    if isinstance(dtype, str):
        name = dtype.removeprefix("numpy.")
    elif isinstance(dtype, type):
        name = dtype.__name__
    else:
        found = getattr(dtype, "name", None)
        if not isinstance(found, str):
            return None
        name = found
    return "bool" if name == "bool_" else name


class Dtypes:
    """One library's element types under numty's names.

    `DTYPE_INFO`, `DTYPES`, `NAME_OF_KIND_SIZE` and `WEAK_DEFAULT` are as
    in `shaperules.dtypes`, and so are `canonical`, `kind_bits_name`,
    `promote`, `promote_all` and `promote_weak`, for this library. A
    promotion the library refuses (torch's `uint16` with `int8`) is None,
    as a type it does not have is.

    `pairs`, `casts`, `weak_of` and `rank` are the tables compiled, read
    by the rules of `shaperules.dtypes`.
    """

    def __init__(self, types: ElementTypes, kind_ordered: bool) -> None:
        names = types.names
        count = len(names)
        self.types = types
        self.kind_ordered = kind_ordered
        self.DTYPE_INFO: Mapping[str, tuple[str, int]] = types.kinds
        self.DTYPES: tuple[str, ...] = names
        of_kind_size: dict[tuple[str, int], str] = {}
        for name in names:
            of_kind_size.setdefault(types.kinds[name], name)
        self.NAME_OF_KIND_SIZE: Mapping[tuple[str, int], str] = MappingProxyType(of_kind_size)
        """The first type of a kind and size in the registry's order: `float16` before `bfloat16`."""
        self.WEAK_DEFAULT: Mapping[type, str] = types.weak_default
        self.pairs: Mapping[tuple[str, str], str] = MappingProxyType({
            (a, b): NAMES[code]
            for i, a in enumerate(names)
            for j, b in enumerate(names)
            if (code := types.promotion[i * count + j]) in NAMES
        })
        """The promotion of two types, where the library promotes them to a registered type."""
        self.casts: frozenset[tuple[str, str]] = frozenset(
            (a, b) for i, a in enumerate(names) for j, b in enumerate(names) if types.can_cast[i * count + j] == "1"
        )
        """The pairs the library casts safely, from the first to the second."""
        self.weak_of: Mapping[tuple[type, str], str] = MappingProxyType({
            (scalar, strong): NAMES[code]
            for scalar, cells in types.weak.items()
            for strong, code in zip(names, cells, strict=True)
            if code in NAMES
        })
        """An array of a type beside a Python number of a type, where the library promotes them."""
        self.rank: Mapping[str, int] = MappingProxyType({
            name: KIND_ORDER.index(kind) for name, (kind, _) in types.kinds.items()
        })
        spelled = {name: name for name in names} | {"bool_": "bool"} | dict(types.aliases)
        self._spelled: dict[str, str] = spelled | {"numpy." + text: name for text, name in spelled.items()}
        """Each name the library reads as one of its types, the fast path of `canonical`."""

    def __repr__(self) -> str:
        return f"<element types of {self.types.version}: {len(self.DTYPES)}>"

    def canonical(self, dtype: object) -> str | type | None:
        """Read an element type from what a caller wrote, as `shaperules.dtypes.canonical` does.

        A type the library makes as another, such as `int64` in JAX's
        32-bit mode, reads as the one it makes.
        """
        if type(dtype) is str:
            found = self._spelled.get(dtype)
            if found is not None:
                return found
        name = read_name(dtype)
        if name is None or isinstance(name, type):
            return name
        name = self.types.aliases.get(name, name)
        return name if name in self.DTYPE_INFO else None

    def kind_bits_name(self, kind: str, bits: int) -> str | None:
        """The type of a kind and a width in bits, the first in the registry's order."""
        if bits % 8:
            return None
        return self.NAME_OF_KIND_SIZE.get((kind, bits // 8))

    def promote(self, a: str, b: str) -> str | None:
        """The type two arrays promote to; None where the library has not both or refuses them."""
        return self.pairs.get((a, b))

    def promote_all(self, names: Iterable[str]) -> str | None:
        """The type several arrays promote to: `promote` folded in the library's order.

        By kind from the highest for NumPy and JAX, in the order given for
        torch. None when none is given, or for a type the library does
        not have or a pair it refuses on the way.
        """
        listed = list(names)
        if not listed or any(name not in self.rank for name in listed):
            return None
        return self.fold(listed)

    def fold(self, listed: list[str]) -> str | None:
        """`promote` folded over types the library has; None where it refuses a pair on the way."""
        if self.kind_ordered:
            listed = sorted(listed, key=self.rank.__getitem__)
        result = listed[0]
        pairs = self.pairs
        for name in listed[1:]:
            found = pairs.get((result, name))
            if found is None:
                return None
            result = found
        return result

    def promote_weak(self, scalar: type, strong: str) -> str | None:
        """The type of an array beside a Python number of the type `scalar`; None where not promoted."""
        return self.weak_of.get((scalar, strong))
