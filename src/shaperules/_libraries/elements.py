"""A library's element types under the names `shaperules.dtypes` gives NumPy's, read from its tables.

`Library.dtypes` is one of these. numty reads `DTYPE_INFO`,
`WEAK_DEFAULT` and the `promote` functions of `shaperules.dtypes`, which
stay NumPy's; the same names here answer for the library. Nothing is
written by hand: each answer is a cell of the library's `ElementTypes`,
and the promotion of several types is the promotion of two folded, in
the order the library folds them.
"""
from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

from .codes import CASTINGS, NAMES

if TYPE_CHECKING:
    from .records import ElementTypes

KIND_ORDER = "cfiub"
"""The kinds from the highest, the order a kind-ordered fold takes the types in."""

PYTHON_TYPES: tuple[type, ...] = (bool, int, float, complex)
"""The Python numbers, in the order a weak table lists them."""

SWAPPED = frozenset({"<", ">"})
"""The `byteorder` of a NumPy dtype not in the machine's order: NumPy writes the machine's own as `=`."""


def numpy_scalar_name(dtype: type) -> str | None:
    """The name of the dtype NumPy makes of a scalar type, where it is not the type's own: `np.longlong` is `int64`.

    NumPy is not imported here: a NumPy scalar type comes only from a NumPy already imported.
    """
    numpy = sys.modules.get("numpy")
    if numpy is None or not issubclass(dtype, numpy.generic):
        return None
    try:
        name = numpy.dtype(dtype).name
    except TypeError:
        return None
    return name if isinstance(name, str) else None


def given_name(dtype: object, known: Mapping[str, object]) -> str | None:
    """The name a caller wrote for an element type, before any alias.

    None for no name, or for a byte order not the machine's.

    Only exact strings, NumPy dtypes or scalar types, and `torch.dtype`
    objects are read: arbitrary objects with a `.name` attribute are not.
    A NumPy scalar type whose own name is not one of `known` reads as the
    dtype NumPy makes of it.
    """
    if type(dtype) is str:
        return dtype.removeprefix("numpy.")
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        if isinstance(dtype, numpy.dtype):
            if dtype.byteorder in SWAPPED:
                return None
            return dtype.name if isinstance(dtype.name, str) else None
        if isinstance(dtype, type) and issubclass(dtype, numpy.generic):
            name = dtype.__name__
            if name not in known:
                name = numpy_scalar_name(dtype) or name
            return name
    torch = sys.modules.get("torch")
    if torch is not None:
        torch_dtype = getattr(torch, "dtype", None)
        if isinstance(torch_dtype, type) and isinstance(dtype, torch_dtype):
            return str(dtype).removeprefix("torch.")
    return None


class Dtypes:
    """One library's element types under numty's names.

    `DTYPE_INFO`, `DTYPES`, `NAME_OF_KIND_SIZE` and `WEAK_DEFAULT` are as
    in `shaperules.dtypes`, and so are `canonical`, `kind_bits_name`,
    `promote`, `promote_all` and `promote_weak`, for this library. A
    promotion the library refuses (torch's `uint16` with `int8`) is None,
    as a type it does not have is.

    `pairs`, `cast_rule`, `casts`, `weak_of`, `rank` and `by_value` are the tables
    compiled, read by the rules of `shaperules.dtypes`. They are plain
    dictionaries, for speed: read them, never change them.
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
        self.pairs: dict[tuple[str, str], str] = {
            (a, b): NAMES[code]
            for i, a in enumerate(names)
            for j, b in enumerate(names)
            if (code := types.promotion[i * count + j]) in NAMES
        }
        """The promotion of two types, where the library promotes them to a registered type."""
        order = {code: i for i, code in enumerate(CASTINGS.values())}
        self.cast_rule: dict[tuple[str, str], int] = {
            (a, b): order[cell]
            for i, a in enumerate(names)
            for j, b in enumerate(names)
            if (cell := types.can_cast[i * count + j]) in order
        }
        """The strictest casting rule under which the library casts the first type to the second.

        The rule is its place in `codes.CASTINGS`. A pair the library casts
        under none of its rules is missing.
        """
        self.castings: tuple[str, ...] = types.castings
        """The casting rules the library's `can_cast` takes."""
        safe = list(CASTINGS).index("safe")
        self.casts: frozenset[tuple[str, str]] = frozenset(
            pair for pair, rule in self.cast_rule.items() if rule <= safe
        )
        """The pairs the library casts safely, from the first to the second."""
        self.weak_of: dict[tuple[type, str], str] = {
            (scalar, strong): NAMES[code]
            for scalar, cells in types.weak.items()
            for strong, code in zip(names, cells, strict=True)
            if code in NAMES
        }
        """An array of a type beside a Python number of a type, where the library promotes them."""
        self.numbers_promoted: bool = bool(self.weak_of)
        """Whether `result_type` takes a Python number: False where it promotes none beside an array of any type.

        MLX's `result_type` takes arrays and element types only, and refuses
        a Python number with `ValueError`, alone or beside them, every cell
        of its `weak` table.
        """
        self.rank: dict[str, int] = {name: KIND_ORDER.index(kind) for name, (kind, _) in types.kinds.items()}
        self.by_value: bool = types.int_values is not None
        """Whether what a Python int does by its value is tabulated."""
        self._known: dict[str, tuple[str, int]] = dict(types.kinds)
        self._aliases: dict[str, str] = dict(types.aliases)
        spelled = {name: name for name in names} | {"bool_": "bool"} | self._aliases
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
            return self._spelled.get(dtype)
        if dtype is bool:
            return "bool"
        if dtype is int or dtype is float or dtype is complex:
            assert isinstance(dtype, type)
            return dtype
        name = given_name(dtype, self._spelled)
        if name is None:
            return None
        if name == "bool_":
            name = "bool"
        if self._aliases:
            name = self._aliases.get(name, name)
        return name if name in self._known else None

    def made_as_another(self, dtype: object) -> bool:
        """Whether the library makes `dtype` as another of its types, as JAX's 32-bit mode makes `int64` as `int32`."""
        if not self._aliases:
            return False
        return given_name(dtype, self._spelled) in self._aliases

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
        rank = self.rank
        if not listed or any(name not in rank for name in listed):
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
