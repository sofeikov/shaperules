"""Independent oracle for `QF_MDO` queries: an exact evaluator, exhaustive search, stock Z3 and query generators.

This module is the second opinion the exact `QF_MDO` solver is tested against, so it is written
from the definition of the fragment only (section 1 of `experimental/tensor_nia/qf-mdo-spec.md`):
names range over the non-negative integers, a literal compares two monomials `c * x**e * ...` or
states `d | monomial`, and a formula is any Boolean combination of literals. It imports nothing
from `experimental/`, not even the classifier or the lowering: a fault shared with the solver
would hide in both.

- `evaluate(assertions, model)` decides a Z3 formula at a point with Python integers.
- `solutions(assertions, box)` and `brute_force(assertions, box)` search a box exhaustively.
- `z3_verdict(assertions, timeout_ms)` and `z3_answer` ask stock Z3 in a process of its own.
- `generate(family, seed)` and the Hypothesis strategy `queries(family)` draw queries, and
  `known_verdict(query)` gives the answer of a query from the cheapest source that has it.

For example, `generate(Family.TIGHT_PAIRS, 3)` is the same `MdoQuery` in every run, and
`brute_force(query.assertions, query.box) is None` proves it unsatisfiable when `query.box` is set.
"""
from __future__ import annotations

import atexit
import ctypes
import itertools
import json
import math
import random
import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeVar

import numpy as np
import z3
from hypothesis import strategies as st

_T = TypeVar("_T")

# --------------------------------------------------------------------------------------------
# The exact evaluator
# --------------------------------------------------------------------------------------------


class Verdict(StrEnum):
    """Answer to a satisfiability question."""

    SAT = "sat"
    UNSAT = "unsat"
    UNKNOWN = "unknown"


class UnsupportedNode(ValueError):
    """An AST holds an operator or a sort the oracle does not evaluate."""


class UndefinedValue(ArithmeticError):
    """The truth of a formula at a point hangs on a division by zero or a negative power."""


class SearchTooLarge(RuntimeError):
    """An exhaustive search met its limit on points, so it answers nothing."""


class _Code(StrEnum):
    """Operators of a compiled formula."""

    CONST = "const"
    NAME = "name"
    ADD = "add"
    SUB = "sub"
    NEG = "neg"
    MUL = "mul"
    DIV = "div"
    MOD = "mod"
    REM = "rem"
    ABS = "abs"
    POWER = "power"
    ITE = "ite"
    EQ = "eq"
    DISTINCT = "distinct"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"
    NOT = "not"
    AND = "and"
    OR = "or"
    XOR = "xor"
    IMPLIES = "implies"


_CODES: Mapping[int, _Code] = {
    z3.Z3_OP_ADD: _Code.ADD,
    z3.Z3_OP_SUB: _Code.SUB,
    z3.Z3_OP_UMINUS: _Code.NEG,
    z3.Z3_OP_MUL: _Code.MUL,
    z3.Z3_OP_IDIV: _Code.DIV,
    z3.Z3_OP_MOD: _Code.MOD,
    z3.Z3_OP_REM: _Code.REM,
    z3.Z3_OP_ABS: _Code.ABS,
    z3.Z3_OP_POWER: _Code.POWER,
    z3.Z3_OP_ITE: _Code.ITE,
    z3.Z3_OP_EQ: _Code.EQ,
    z3.Z3_OP_DISTINCT: _Code.DISTINCT,
    z3.Z3_OP_LT: _Code.LT,
    z3.Z3_OP_LE: _Code.LE,
    z3.Z3_OP_GT: _Code.GT,
    z3.Z3_OP_GE: _Code.GE,
    z3.Z3_OP_NOT: _Code.NOT,
    z3.Z3_OP_AND: _Code.AND,
    z3.Z3_OP_OR: _Code.OR,
    z3.Z3_OP_XOR: _Code.XOR,
    z3.Z3_OP_IMPLIES: _Code.IMPLIES,
}

_ARITIES: Mapping[_Code, int] = {
    # Z3 nests a difference of many terms, unlike a sum.
    _Code.SUB: 2,
    _Code.NEG: 1,
    _Code.DIV: 2,
    _Code.MOD: 2,
    _Code.REM: 2,
    _Code.ABS: 1,
    _Code.POWER: 2,
    _Code.ITE: 3,
    _Code.EQ: 2,
    _Code.LT: 2,
    _Code.LE: 2,
    _Code.GT: 2,
    _Code.GE: 2,
    _Code.NOT: 1,
    _Code.IMPLIES: 2,
}
"""Exact argument counts; every other operator takes one argument or more, `AND`/`OR` also none."""


@dataclass(frozen=True)
class _Step:
    """One node of a compiled formula.

    Attributes:
        code: Operator of the node.
        args: Positions of the arguments in the program, all smaller than the node's own.
        value: The constant of a `CONST`, the symbol of a `NAME`, else `None`.
        is_bool: Whether the node is Boolean, not an integer.
    """

    code: _Code
    args: tuple[int, ...]
    value: int | str | None
    is_bool: bool


@dataclass(frozen=True)
class _Program:
    """A list of assertions as one straight-line program over shared nodes.

    Attributes:
        steps: Nodes in an order in which arguments come first.
        roots: Positions of the assertions.
        names: Free names mapped to whether they are Boolean, in order of first appearance.
    """

    steps: tuple[_Step, ...]
    roots: tuple[int, ...]
    names: Mapping[str, bool]


def numeral_value(numeral: Any) -> int:
    """Read a Z3 integer numeral of any size without decimal text.

    Z3's `as_long` goes through a decimal string, which Python refuses above 4300 digits and which
    costs quadratic time. Z3 gives the binary digits of non-negative numerals only.

    Args:
        numeral: Z3 integer numeral.

    Returns:
        Its value.

    Raises:
        UnsupportedNode: If `numeral` is not an integer numeral.
    """
    if not z3.is_int_value(numeral):
        raise UnsupportedNode(f"not an integer numeral: operator {numeral.decl().name()!r}")
    small = ctypes.c_longlong()
    if z3.Z3_get_numeral_int64(numeral.ctx_ref(), numeral.as_ast(), small):
        return small.value
    if z3.Z3_algebraic_sign(numeral.ctx_ref(), numeral.as_ast()) < 0:
        return -numeral_value(z3.simplify(-numeral))
    return int(numeral.as_binary_string(), 2)


def _leaf(node: Any) -> _Step:
    """Compile a node without arguments: a numeral, a truth value or a free name.

    Args:
        node: Z3 application without arguments.

    Returns:
        The compiled step.

    Raises:
        UnsupportedNode: If the node is no integer or Boolean leaf.
    """
    kind = node.decl().kind()
    if kind == z3.Z3_OP_TRUE:
        return _Step(_Code.CONST, (), True, True)
    if kind == z3.Z3_OP_FALSE:
        return _Step(_Code.CONST, (), False, True)
    if kind == z3.Z3_OP_ANUM and z3.is_int(node):
        return _Step(_Code.CONST, (), numeral_value(node), False)
    if kind == z3.Z3_OP_UNINTERPRETED and (z3.is_bool(node) or z3.is_int(node)):
        return _Step(_Code.NAME, (), node.decl().name(), z3.is_bool(node))
    raise UnsupportedNode(f"leaf {node.decl().name()!r} of sort {node.sort()}")


def _compile(assertions: Iterable[Any]) -> _Program:
    """Compile Z3 assertions into a program; shared subterms become one step.

    Args:
        assertions: Z3 Boolean expressions of one context.

    Returns:
        The compiled program.

    Raises:
        UnsupportedNode: If an operator or a sort is not supported, if a name has two sorts, or if
            the assertions belong to more than one context.
    """
    # The tuple keeps every assertion alive: Z3 reuses the ids of freed nodes.
    held = tuple(assertions)
    steps: list[_Step] = []
    positions: dict[int, int] = {}
    names: dict[str, bool] = {}
    for assertion in held:
        if not z3.is_expr(assertion) or not z3.is_bool(assertion):
            raise UnsupportedNode(f"an assertion of type {type(assertion).__name__} is not a Z3 formula")
        if assertion.ctx is not held[0].ctx:
            raise UnsupportedNode("the assertions belong to more than one Z3 context")
        stack: list[tuple[Any, list[Any] | None]] = [(assertion, None)]
        while stack:
            node, children = stack.pop()
            if node.get_id() in positions:
                continue
            if not z3.is_app(node):
                raise UnsupportedNode("quantifiers and bound variables are outside the oracle")
            if children is None and node.num_args() > 0:
                children = node.children()
                stack.append((node, children))
                stack.extend((child, None) for child in children)
                continue
            if children is None and node.decl().kind() not in (z3.Z3_OP_AND, z3.Z3_OP_OR):
                step = _leaf(node)
                if step.code is _Code.NAME:
                    assert isinstance(step.value, str)
                    if names.setdefault(step.value, step.is_bool) != step.is_bool:
                        raise UnsupportedNode(f"name {step.value!r} has two sorts")
            else:
                code = _CODES.get(node.decl().kind())
                args = tuple(positions[child.get_id()] for child in children or ())
                if code is None or not (z3.is_bool(node) or z3.is_int(node)):
                    raise UnsupportedNode(f"operator {node.decl().name()!r} of sort {node.sort()}")
                if len(args) != _ARITIES.get(code, len(args)):
                    raise UnsupportedNode(f"operator {node.decl().name()!r} with {len(args)} arguments")
                step = _Step(code, args, None, z3.is_bool(node))
            positions[node.get_id()] = len(steps)
            steps.append(step)
    return _Program(tuple(steps), tuple(positions[assertion.get_id()] for assertion in held), names)


def _all_of(values: Iterable[Any]) -> bool | None:
    """Conjunction where `None` is a truth value nothing is known about.

    Args:
        values: Truth values or `None`.

    Returns:
        `False` if one value is false, else `None` if one is undefined, else `True`.
    """
    result: bool | None = True
    for value in values:
        if value is None:
            result = None
        elif not value:
            return False
    return result


def _negate(value: bool | None) -> bool | None:
    """Negation where `None` is a truth value nothing is known about.

    Args:
        value: Truth value or `None`.

    Returns:
        The opposite truth value, or `None`.
    """
    return None if value is None else not value


def _exact_step(code: _Code, args: Sequence[Any]) -> Any:
    """Apply one operator to Python integers and truth values.

    `None` stands for the value of a division by zero or of a negative power, which Z3 leaves open.
    An operator returns `None` unless its result is the same for every such value.

    Args:
        code: Operator, neither `CONST` nor `NAME`.
        args: Argument values.

    Returns:
        The value, or `None` if it is not determined.
    """
    if code is _Code.AND:
        return _all_of(args)
    if code is _Code.OR:
        return _negate(_all_of(_negate(arg) for arg in args))
    if code is _Code.IMPLIES:
        return _negate(_all_of((args[0], _negate(args[1]))))
    if code is _Code.ITE:
        condition, then, other = args
        if condition is None:
            return then if then is not None and then == other else None
        return then if condition else other
    if code is _Code.MUL and 0 in args:
        return 0
    if None in args:
        return None
    if code is _Code.NOT:
        return not args[0]
    if code is _Code.ADD:
        return sum(args)
    if code is _Code.MUL:
        return math.prod(args)
    if code is _Code.SUB:
        return args[0] - args[1]
    if code is _Code.NEG:
        return -args[0]
    if code is _Code.ABS:
        return abs(args[0])
    if code is _Code.POWER:
        return args[0] ** args[1] if args[1] >= 0 else None
    if code in (_Code.DIV, _Code.MOD, _Code.REM):
        dividend, divisor = args
        if divisor == 0:
            return None
        # SMT-LIB: dividend = divisor * quotient + remainder with 0 <= remainder < |divisor|.
        remainder = dividend % abs(divisor)
        if code is _Code.DIV:
            return (dividend - remainder) // divisor
        # Z3's own `rem` is `mod` with the sign of the divisor.
        return remainder if code is _Code.MOD or divisor > 0 else -remainder
    if code is _Code.EQ:
        return args[0] == args[1]
    if code is _Code.DISTINCT:
        return len(set(args)) == len(args)
    if code is _Code.XOR:
        return sum(args) % 2 == 1
    if code is _Code.LT:
        return args[0] < args[1]
    if code is _Code.LE:
        return args[0] <= args[1]
    if code is _Code.GT:
        return args[0] > args[1]
    assert code is _Code.GE, code
    return args[0] >= args[1]


def evaluate(assertions: Iterable[Any], model: Mapping[str, int]) -> bool:
    """Decide whether a point satisfies Z3 assertions, with exact Python integers.

    Supports integer and Boolean names, numerals of any size, `+`, `-`, `*`, `div`, `mod`, `rem`,
    `abs`, powers, `ite`, `=`, `distinct`, the orderings and all connectives, at any depth, with
    Z3's meaning of `div` and `mod` for negative numbers. No integer is turned into text, so models
    with hundreds of thousands of bits are fine. For example, `evaluate([x * y == 6], {"x": 2,
    "y": 3})` is `True`.

    Args:
        assertions: Z3 Boolean expressions of one context, read as a conjunction.
        model: Value of every free name: `int` for an integer name, `bool` for a Boolean one.
            Names the assertions do not mention are ignored.

    Returns:
        Whether every assertion holds.

    Raises:
        UnsupportedNode: If an operator or a sort is not supported.
        UndefinedValue: If the answer depends on the value of a division by zero or of a negative
            power, which Z3 leaves open.
        KeyError: If `model` does not give a free name.
        TypeError: If a value has the wrong type, for example a `float` or a `Fraction`.
    """
    program = _compile(assertions)
    values: list[Any] = []
    for step in program.steps:
        if step.code is _Code.CONST:
            values.append(step.value)
        elif step.code is _Code.NAME:
            assert isinstance(step.value, str)
            value = model[step.value]
            wanted = bool if step.is_bool else int
            if type(value) is not wanted:
                raise TypeError(f"{step.value!r} has a value of type {type(value).__name__}, not {wanted.__name__}")
            values.append(value)
        else:
            values.append(_exact_step(step.code, [values[arg] for arg in step.args]))
    verdict = _all_of(values[root] for root in program.roots)
    if verdict is None:
        raise UndefinedValue("the assertions depend on a division by zero or a negative power")
    return verdict


# --------------------------------------------------------------------------------------------
# Exhaustive search
# --------------------------------------------------------------------------------------------

Box = int | Mapping[str, int | range]
"""Ranges of an exhaustive search: `30` gives every name `0..30`; a mapping gives each name its own."""

_BLOCK_ROWS = 1 << 16
"""Rows of one NumPy block of the search, small enough to stay in the cache."""

_INT64_SAFE = 1 << 62
"""Nodes whose magnitude may reach this bound are computed with Python integers, not `int64`."""


@dataclass(frozen=True)
class _Stage:
    """One name of the search and the conjuncts that can be checked once it has a value.

    Attributes:
        name: The name this stage gives a value.
        domain: Values to try, or `None` if the name is computed.
        definition: Step that computes the name when `domain` is `None`.
        limits: Range a computed value must lie in, or `None`.
        checks: Conjuncts whose names are all known after this stage.
        order: Steps to evaluate for `checks`, in program order.
        definition_order: Steps to evaluate for `definition`, in program order.
    """

    name: str
    domain: Any | None
    definition: int | None
    limits: range | None
    checks: tuple[int, ...]
    order: tuple[int, ...]
    definition_order: tuple[int, ...]


class _Search:
    """Depth-first join over the names of a program, with one block of NumPy rows per node.

    Attributes:
        program: The compiled assertions.
        stages: Names in search order.
        constant_checks: Conjuncts without names.
        max_points: Limit on the enumerated rows.
        points: Rows enumerated so far.
        wide: Steps whose values may not fit `int64`.
    """

    def __init__(self, program: _Program, box: Box, max_points: int) -> None:
        """Plan the search.

        Args:
            program: The compiled assertions.
            box: Ranges of the names.
            max_points: Limit on the enumerated rows.

        Raises:
            KeyError: If a name has no range and no conjunct computes it.
            UnsupportedNode: If a divisor or an exponent is not a constant the search can use.
        """
        self.program = program
        self.max_points = max_points
        self.points = 0
        self._magnitudes: list[int | None] = [None] * len(program.steps)
        self.wide: set[int] = set()
        self._supports: list[frozenset[str]] = []
        for step in program.steps:
            own = frozenset((step.value,)) if step.code is _Code.NAME and isinstance(step.value, str) else frozenset()
            self._supports.append(own.union(*(self._supports[arg] for arg in step.args)))
        conjuncts = self._conjuncts()
        self.constant_checks = tuple(root for root in conjuncts if not self._supports[root])
        self._bound_steps({})
        self.stages = self._plan(conjuncts, box)

    def _conjuncts(self) -> list[int]:
        """Flatten the assertions through nested conjunctions.

        Returns:
            Positions of the conjuncts, without repetitions.
        """
        found: dict[int, None] = {}
        stack = list(reversed(self.program.roots))
        while stack:
            root = stack.pop()
            step = self.program.steps[root]
            if step.code is _Code.AND:
                stack.extend(reversed(step.args))
            else:
                found[root] = None
        return list(found)

    def _closure(self, targets: Iterable[int]) -> tuple[int, ...]:
        """List the steps that some targets need.

        Args:
            targets: Positions of steps.

        Returns:
            Positions of the targets and all their subterms, in program order.
        """
        needed: set[int] = set()
        stack = list(targets)
        while stack:
            position = stack.pop()
            if position not in needed:
                needed.add(position)
                stack.extend(self.program.steps[position].args)
        return tuple(sorted(needed))

    def _constant(self, position: int, what: str) -> int:
        """Read a step that has to be an integer constant.

        Args:
            position: Position of the step.
            what: Role of the step, for the message.

        Returns:
            The constant.

        Raises:
            UnsupportedNode: If the step is not a constant.
        """
        step = self.program.steps[position]
        if step.code is _Code.NEG and self.program.steps[step.args[0]].code is _Code.CONST:
            return -self._constant(step.args[0], what)
        if step.code is not _Code.CONST:
            raise UnsupportedNode(f"the search needs a constant {what}")
        assert isinstance(step.value, int)
        return step.value

    def _bound_steps(self, name_bounds: Mapping[str, int]) -> None:
        """Bound the magnitude of every step whose names are known, and mark the wide ones.

        Args:
            name_bounds: Largest absolute value of every known integer name.

        Raises:
            UnsupportedNode: If a divisor or an exponent is not a constant the search can use.
        """
        for position, step in enumerate(self.program.steps):
            names = self._supports[position]
            if self._magnitudes[position] is not None or not names <= name_bounds.keys():
                continue
            args = [self._magnitudes[arg] or 0 for arg in step.args]
            if step.code is _Code.CONST:
                assert isinstance(step.value, int)
                bound = abs(step.value)
            elif step.code is _Code.NAME:
                assert isinstance(step.value, str)
                bound = name_bounds[step.value]
            elif step.code in (_Code.ADD, _Code.SUB):
                bound = sum(args)
            elif step.code is _Code.MUL:
                bound = math.prod(args)
            elif step.code in (_Code.DIV, _Code.MOD, _Code.REM):
                divisor = self._constant(step.args[1], "divisor")
                if divisor == 0:
                    raise UnsupportedNode("the search does not divide by zero")
                bound = max(args[0], abs(divisor))
            elif step.code is _Code.POWER:
                exponent = self._constant(step.args[1], "exponent")
                if exponent < 0:
                    raise UnsupportedNode("the search does not take negative powers")
                bound = args[0] ** exponent
            elif step.is_bool:
                bound = 1
            else:
                bound = max(args)
            self._magnitudes[position] = bound
            if not step.is_bool and bound >= _INT64_SAFE:
                self.wide.add(position)

    def _definitions(self, conjuncts: Sequence[int]) -> dict[str, list[tuple[int, int]]]:
        """Find the conjuncts `name == term`; the plan uses one once the names of `term` are known.

        Args:
            conjuncts: Positions of the conjuncts.

        Returns:
            For each integer name, pairs of the conjunct and the defining step.
        """
        found: dict[str, list[tuple[int, int]]] = {}
        for root in conjuncts:
            step = self.program.steps[root]
            if step.code is not _Code.EQ:
                continue
            for side, other in (step.args, step.args[::-1]):
                target = self.program.steps[side]
                if target.code is _Code.NAME and not target.is_bool and isinstance(target.value, str):
                    found.setdefault(target.value, []).append((root, other))
        return found

    def _plan(self, conjuncts: Sequence[int], box: Box) -> list[_Stage]:
        """Order the names: computed ones first, then those that decide the most conjuncts.

        Args:
            conjuncts: Positions of the conjuncts.
            box: Ranges of the names.

        Returns:
            One stage per name.

        Raises:
            KeyError: If a name has no range and no conjunct computes it.
        """
        definitions = self._definitions(conjuncts)
        ranges = {name: _range_of(name, is_bool, box) for name, is_bool in self.program.names.items()}
        pending = {root for root in conjuncts if self._supports[root]}
        domains: dict[str, Any] = {}
        for name, values in ranges.items():
            if values is not None:
                own = [root for root in conjuncts if self._supports[root] == {name}]
                domains[name] = self._domain(name, values, own)
        bounds: dict[str, int] = {}
        stages: list[_Stage] = []
        while len(bounds) < len(ranges):
            known = set(bounds)
            chosen: tuple[str, int, int] | None = None
            for name, options in definitions.items():
                if name not in known:
                    ready = [option for option in options if self._supports[option[1]] <= known]
                    if ready:
                        chosen = (name, *ready[0])
                        break
            if chosen is not None:
                name, defining, definition = chosen
                pending.discard(defining)
                magnitude = self._magnitudes[definition]
                assert magnitude is not None
                bounds[name] = magnitude
                # `p:k` names stand for a product: an integer box limits its factors, not the product.
                limits = None if isinstance(box, int) and name.startswith("p:") else ranges[name]
                domain = None
            else:
                name = self._next_name(known, domains, pending)
                definition, limits, domain = None, None, domains[name]
                span = ranges[name]
                assert span is not None
                bounds[name] = max((abs(end) for end in (*span[:1], *span[-1:])), default=0)
            self._bound_steps(bounds)
            checks = tuple(sorted(root for root in pending if self._supports[root] <= bounds.keys()))
            pending.difference_update(checks)
            stages.append(
                _Stage(
                    name,
                    domain,
                    definition,
                    limits,
                    checks,
                    self._closure(checks),
                    () if definition is None else self._closure((definition,)),
                )
            )
        return stages

    def _next_name(self, known: set[str], domains: Mapping[str, Any], pending: Iterable[int]) -> str:
        """Choose the name to enumerate next.

        Args:
            known: Names that already have a value.
            domains: Values to try per name.
            pending: Conjuncts not checked yet.

        Returns:
            The name that completes the most conjuncts, then the one with the fewest values;
            `p:k` names come last, since a definition usually computes them.

        Raises:
            KeyError: If every name left has no range.
        """
        roots = list(pending)
        best: tuple[tuple[bool, int, int], str] | None = None
        for name in domains:
            if name in known:
                continue
            reach = known | {name}
            done = sum(1 for root in roots if self._supports[root] <= reach)
            rank = (name.startswith("p:"), -done, len(domains[name]))
            if best is None or rank < best[0]:
                best = (rank, name)
        if best is None:
            missing = sorted(self.program.names.keys() - known)
            raise KeyError(f"no range for {missing} and no equality that computes them")
        return best[1]

    def _domain(self, name: str, values: range, own: Sequence[int]) -> Any:
        """Filter the range of a name by the conjuncts about that name alone.

        Args:
            name: The name.
            values: Its range.
            own: Conjuncts that mention no other name.

        Returns:
            Array of the values that satisfy `own`.

        Raises:
            ValueError: If the range leaves `int64`.
        """
        if values and max(abs(values[0]), abs(values[-1])) >= _INT64_SAFE:
            raise ValueError(f"the range of {name!r} does not fit 64-bit integers")
        array: Any
        if self.program.names[name]:
            array = np.array([bool(value) for value in values], dtype=np.bool_)
        else:
            # `np.arange` counts its values in floating point and drops some of a range near 2**61.
            array = np.fromiter(values, dtype=np.int64, count=len(values))
        self._count(len(array))
        if own and len(array):
            saved = list(self._magnitudes), set(self.wide)
            self._bound_steps({name: max(abs(values[0]), abs(values[-1]))})
            array = array[self._holds({name: array}, own, self._closure(own), len(array))]
            # A name that an equality computes may leave its range before it is checked, so the search
            # finds its own bounds.
            self._magnitudes, self.wide = saved
        return array

    def _count(self, rows: int) -> None:
        """Count enumerated rows.

        Args:
            rows: Rows to add.

        Raises:
            SearchTooLarge: If the total passes the limit.
        """
        self.points += rows
        if self.points > self.max_points:
            raise SearchTooLarge(f"the search needs more than {self.max_points} points")

    def _values(self, columns: Mapping[str, Any], order: Iterable[int]) -> dict[int, Any]:
        """Evaluate steps on a block of rows.

        Args:
            columns: One array per known name.
            order: Steps to evaluate, arguments first.

        Returns:
            One array per step, of length one when the step holds no name.
        """
        values: dict[int, Any] = {}
        for position in order:
            step = self.program.steps[position]
            wide = position in self.wide
            if step.code is _Code.CONST:
                kind: Any = np.bool_ if step.is_bool else object if wide else np.int64
                values[position] = np.array([step.value], dtype=kind)
            elif step.code is _Code.NAME:
                assert isinstance(step.value, str)
                values[position] = columns[step.value]
            else:
                args = [values[arg] for arg in step.args]
                if wide:
                    args = [arg.astype(object) if arg.dtype == np.int64 else arg for arg in args]
                result = self._array_step(step, args)
                if not wide and result.dtype == object:
                    result = result.astype(np.bool_ if step.is_bool else np.int64)
                values[position] = result
        return values

    def _array_step(self, step: _Step, args: Sequence[Any]) -> Any:
        """Apply one operator to arrays.

        Args:
            step: The step, neither `CONST` nor `NAME`.
            args: Argument arrays, already Python integers if the result may not fit `int64`.

        Returns:
            The array of results.
        """
        code = step.code
        if code is _Code.AND or code is _Code.OR:
            result = np.array([code is _Code.AND])
            for arg in args:
                result = result & arg if code is _Code.AND else result | arg
            return result
        if code in (_Code.ADD, _Code.MUL, _Code.XOR):
            result = args[0]
            for arg in args[1:]:
                if code is _Code.ADD:
                    result = result + arg
                elif code is _Code.MUL:
                    result = result * arg
                else:
                    result = result ^ arg
            return result
        if code in (_Code.DIV, _Code.MOD, _Code.REM):
            divisor = self._constant(step.args[1], "divisor")
            # NumPy, like Python, floors: for a positive divisor that is Z3's `div` and `mod`.
            if code is _Code.DIV:
                quotient = args[0] // np.abs(args[1])
                return quotient if divisor > 0 else -quotient
            remainder = args[0] % np.abs(args[1])
            return remainder if code is _Code.MOD or divisor > 0 else -remainder
        if code is _Code.POWER:
            result = np.ones_like(args[0])
            for _ in range(self._constant(step.args[1], "exponent")):
                result = result * args[0]
            return result
        if code is _Code.DISTINCT:
            result = np.array([True])
            for left, right in itertools.combinations(args, 2):
                result = result & (left != right)
            return result
        if code is _Code.SUB:
            return args[0] - args[1]
        if code is _Code.NEG:
            return -args[0]
        if code is _Code.ABS:
            return np.abs(args[0])
        if code is _Code.ITE:
            return np.where(args[0], args[1], args[2])
        if code is _Code.NOT:
            return ~args[0]
        if code is _Code.IMPLIES:
            return ~args[0] | args[1]
        if code is _Code.EQ:
            return args[0] == args[1]
        if code is _Code.LT:
            return args[0] < args[1]
        if code is _Code.LE:
            return args[0] <= args[1]
        if code is _Code.GT:
            return args[0] > args[1]
        assert code is _Code.GE, code
        return args[0] >= args[1]

    def _holds(self, columns: Mapping[str, Any], checks: Iterable[int], order: Iterable[int], rows: int) -> Any:
        """Check conjuncts on a block of rows.

        Args:
            columns: One array per known name.
            checks: Conjuncts to check.
            order: Steps the checks need.
            rows: Number of rows of the block.

        Returns:
            Boolean mask of the rows on which every check holds.
        """
        values = self._values(columns, order)
        mask = np.ones(rows, dtype=np.bool_)
        for check in checks:
            mask &= values[check]
        return mask

    def rows(self, depth: int, columns: Mapping[str, Any], count: int) -> Iterator[dict[str, int]]:
        """Extend a block of partial solutions by the stages from `depth` on.

        Args:
            depth: Index of the next stage.
            columns: One array per name of the stages before `depth`.
            count: Number of rows of the block.

        Yields:
            Every solution that extends a row of the block.
        """
        if count == 0:
            return
        if depth == len(self.stages):
            for row in range(count):
                point = {name: columns[name][row] for name in self.program.names}
                yield {name: value.item() if isinstance(value, np.generic) else value for name, value in point.items()}
            return
        stage = self.stages[depth]
        if stage.domain is None:
            assert stage.definition is not None
            column = self._values(columns, stage.definition_order)[stage.definition]
            grown = {**columns, stage.name: np.broadcast_to(column, (count,))}
            blocks: Iterable[tuple[dict[str, Any], int]] = [(grown, count)]
        else:
            blocks = self._products(columns, count, stage)
        for block, size in blocks:
            mask = self._holds(block, stage.checks, stage.order, size)
            if stage.limits is not None:
                mask &= self._inside(block[stage.name], stage.limits)
            kept = {name: column[mask] for name, column in block.items()}
            yield from self.rows(depth + 1, kept, int(np.count_nonzero(mask)))

    def _inside(self, column: Any, span: range) -> Any:
        """Check which values lie in a range.

        Args:
            column: Array of integers.
            span: The range.

        Returns:
            Boolean mask, or `False` for an empty range.
        """
        if not span:
            return False
        low, high = min(span[0], span[-1]), max(span[0], span[-1])
        return (column >= low) & (column <= high) & ((column - low) % abs(span.step) == 0)

    def _products(self, columns: Mapping[str, Any], count: int, stage: _Stage) -> Iterator[tuple[dict[str, Any], int]]:
        """Combine each row of a block with each value of a stage, one bounded block at a time.

        Args:
            columns: One array per known name.
            count: Number of rows of the block.
            stage: Stage with a domain.

        Yields:
            Pairs of the extended block and its number of rows.
        """
        domain = stage.domain
        assert domain is not None
        width = len(domain)
        if width == 0:
            return
        step = max(1, _BLOCK_ROWS // width)
        for start in range(0, count, step):
            stop = min(count, start + step)
            self._count((stop - start) * width)
            block = {name: np.repeat(column[start:stop], width) for name, column in columns.items()}
            block[stage.name] = np.tile(domain, stop - start)
            yield block, (stop - start) * width


def _range_of(name: str, is_bool: bool, box: Box) -> range | None:
    """Range of a name in a box.

    Args:
        name: The name.
        is_bool: Whether the name is Boolean.
        box: The box.

    Returns:
        The range, or `None` if the box does not give the name one.
    """
    if is_bool:
        return range(2)
    if isinstance(box, int):
        return range(box + 1)
    given = box.get(name)
    return range(given + 1) if isinstance(given, int) else given


def solutions(assertions: Iterable[Any], box: Box, *, max_points: int = 50_000_000) -> Iterator[dict[str, int]]:
    """Enumerate every solution of Z3 assertions in a box, each exactly once.

    The search gives the names values one by one, computes a name when an equality `name == term`
    allows it, and checks a conjunct as soon as its names are known. Sums and products that may
    leave `int64` are computed with Python integers, so the answer is exact for any constant.

    Args:
        assertions: Z3 Boolean expressions of one context, read as a conjunction. Divisors must
            be non-zero constants and exponents non-negative constants.
        box: `n` gives every integer name the range `0..n`; a mapping gives each name an inclusive
            upper bound or a `range`. A name of the form `p:k` that an equality defines is computed
            and not limited by an integer box; a name missing in a mapping has to be computed by an
            equality. Boolean names take both values.
        max_points: Limit on the enumerated rows.

    Yields:
        Solutions with a value for every free name, in a fixed order that is not sorted.

    Raises:
        KeyError: If a name has no range and no equality computes it.
        SearchTooLarge: If the search needs more than `max_points` rows.
        UnsupportedNode: If an operator, a sort, a divisor or an exponent is not supported.
        ValueError: If a range leaves 64-bit integers.
    """
    search = _Search(_compile(assertions), box, max_points)
    if not search._holds({}, search.constant_checks, search._closure(search.constant_checks), 1).all():
        return
    yield from search.rows(0, {}, 1)


def brute_force(assertions: Iterable[Any], box: Box, *, max_points: int = 50_000_000) -> dict[str, int] | None:
    """Search a box exhaustively for a solution of Z3 assertions.

    For example, `brute_force([x * y == 6, x > y, y > 1], 30)` is `{"x": 3, "y": 2}`.

    Args:
        assertions: Z3 Boolean expressions as for `solutions`.
        box: Box as for `solutions`.
        max_points: Limit on the enumerated rows.

    Returns:
        A solution, checked with `evaluate`, or `None` when the box holds none. `None` says
        nothing about points outside the box.

    Raises:
        KeyError: If a name has no range and no equality computes it.
        SearchTooLarge: If the search needs more than `max_points` rows.
        UnsupportedNode: If an operator, a sort, a divisor or an exponent is not supported.
        AssertionError: If the solution found does not satisfy the assertions.
    """
    held = tuple(assertions)
    found = next(solutions(held, box, max_points=max_points), None)
    if found is not None and not evaluate(held, found):
        raise AssertionError("the search returned a point that is not a solution")
    return found


# --------------------------------------------------------------------------------------------
# Stock Z3
# --------------------------------------------------------------------------------------------


_CHILD_PROGRAM = """
import json, sys, z3
sys.set_int_max_str_digits(0)
print("ready", flush=True)
for line in sys.stdin:
    text, names, timeout_ms = json.loads(line)
    context = z3.Context()
    solver = z3.Solver(ctx=context)
    solver.set("timeout", timeout_ms)
    solver.add(z3.parse_smt2_string(text, ctx=context))
    try:
        verdict = str(solver.check())
    except z3.Z3Exception:
        verdict = "unknown"
    values = {}
    if verdict == "sat":
        model = solver.model()
        for name, is_bool in names.items():
            symbol = z3.Bool(name, context) if is_bool else z3.Int(name, context)
            value = model.eval(symbol, model_completion=True)
            values[name] = z3.is_true(value) if is_bool else hex(value.as_long())
    print(json.dumps([verdict, values]), flush=True)
"""
"""Loop of the child process that runs Z3; integers come back in hexadecimal, which has no size limit."""

_GRACE_SECONDS = 0.5
"""Time Z3 gets to notice its own time limit before its process is killed."""


class _Z3Process:
    """A child process that answers one query after the other and can be killed.

    Z3 does not look at its time limit while it computes with huge integers: a dozen squares
    `x0*x0 - x1 == 0, x1*x1 - x2 == 0, ...` keep it busy long after a limit of 50 ms.
    """

    def __init__(self) -> None:
        """Prepare the process without starting it."""
        self._process: subprocess.Popen[str] | None = None

    def _start(self) -> subprocess.Popen[str]:
        """Start the process, or give the one that runs.

        Returns:
            The running process.
        """
        if self._process is None or self._process.poll() is not None:
            command = [sys.executable, "-c", _CHILD_PROGRAM]
            self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            assert self._process.stdout is not None
            # The time to import Z3 does not count against the first query.
            if self._process.stdout.readline() != "ready\n":
                raise RuntimeError("the Z3 process did not start")
        return self._process

    def ask(self, text: str, names: Mapping[str, bool], timeout_ms: int) -> tuple[str, dict[str, Any]]:
        """Decide one query.

        Args:
            text: The query in SMT-LIB.
            names: Free names mapped to whether they are Boolean.
            timeout_ms: Time limit in milliseconds.

        Returns:
            The verdict of Z3 and the values of a model, `("unknown", {})` if the process had to be
            killed or crashed.
        """
        process = self._start()
        assert process.stdin is not None and process.stdout is not None
        timer = threading.Timer(timeout_ms / 1000 + _GRACE_SECONDS, process.kill)
        timer.start()
        try:
            process.stdin.write(json.dumps([text, dict(names), timeout_ms]) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
        except BrokenPipeError:
            line = ""
        finally:
            timer.cancel()
        if not line.endswith("\n"):
            self.stop()
            return "unknown", {}
        verdict, values = json.loads(line)
        return verdict, values

    def stop(self) -> None:
        """End the process; the next query starts a new one."""
        process, self._process = self._process, None
        if process is not None:
            process.kill()
            process.communicate()


_Z3_PROCESS = _Z3Process()
atexit.register(_Z3_PROCESS.stop)


@dataclass(frozen=True)
class Z3Answer:
    """Answer of stock Z3.

    Attributes:
        verdict: Z3's verdict.
        model: Value of every free name when the verdict is `SAT`, else `None`. It satisfies the
            assertions by `evaluate`.
    """

    verdict: Verdict
    model: Mapping[str, int] | None


def z3_answer(assertions: Iterable[Any], timeout_ms: int) -> Z3Answer:
    """Ask Z3's default solver, in a context and a process of its own, and check its model.

    Args:
        assertions: Z3 Boolean expressions of one context, read as a conjunction.
        timeout_ms: Time limit of the check in milliseconds. It is firm: when Z3 overruns it by
            half a second, its process is killed and the verdict is `UNKNOWN`.

    Returns:
        The verdict and, for `SAT`, a checked model.

    Raises:
        AssertionError: If Z3 answers `sat` with a model that `evaluate` refuses.
        UndefinedValue: If the assertions depend on a division by zero under Z3's model.
        UnsupportedNode: If an operator or a sort is not supported.
    """
    held = tuple(assertions)
    names = _compile(held).names
    writer = z3.Solver(ctx=held[0].ctx if held else None)
    writer.add(held)
    status, values = _Z3_PROCESS.ask(writer.to_smt2(), names, timeout_ms)
    verdict = Verdict(status)
    if verdict is not Verdict.SAT:
        return Z3Answer(verdict, None)
    model = {name: value if names[name] else int(value, 16) for name, value in values.items()}
    if not evaluate(held, model):
        raise AssertionError("Z3 answered sat with a point that is not a solution")
    return Z3Answer(Verdict.SAT, model)


def z3_verdict(assertions: Iterable[Any], timeout_ms: int) -> Verdict:
    """Ask Z3's default solver, in a context and a process of its own, for a verdict only.

    Args:
        assertions: Z3 Boolean expressions of one context, read as a conjunction.
        timeout_ms: Firm time limit of the check in milliseconds; see `z3_answer`.

    Returns:
        The verdict; `UNKNOWN` when the time runs out.

    Raises:
        AssertionError: If Z3 answers `sat` with a model that `evaluate` refuses.
    """
    return z3_answer(assertions, timeout_ms).verdict


# --------------------------------------------------------------------------------------------
# Literals of the fragment and their Z3 spellings
# --------------------------------------------------------------------------------------------


class _Relation(StrEnum):
    """Comparison of two monomials."""

    EQ = "=="
    NE = "!="
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="


_NEGATED: Mapping[_Relation, _Relation] = {
    _Relation.EQ: _Relation.NE,
    _Relation.NE: _Relation.EQ,
    _Relation.LT: _Relation.GE,
    _Relation.LE: _Relation.GT,
    _Relation.GT: _Relation.LE,
    _Relation.GE: _Relation.LT,
}

_MIRRORED: Mapping[_Relation, _Relation] = {
    _Relation.EQ: _Relation.EQ,
    _Relation.NE: _Relation.NE,
    _Relation.LT: _Relation.GT,
    _Relation.LE: _Relation.GE,
    _Relation.GT: _Relation.LT,
    _Relation.GE: _Relation.LE,
}

_ORDERINGS = (_Relation.LE, _Relation.LT, _Relation.GE, _Relation.GT)


def _compare(left: Any, relation: _Relation, right: Any) -> Any:
    """Compare two values, Python integers or Z3 terms.

    Args:
        left: Left side.
        relation: The comparison.
        right: Right side.

    Returns:
        A `bool` for integers, a Z3 formula for terms.
    """
    if relation is _Relation.EQ:
        return left == right
    if relation is _Relation.NE:
        return left != right
    if relation is _Relation.LT:
        return left < right
    if relation is _Relation.LE:
        return left <= right
    if relation is _Relation.GT:
        return left > right
    return left >= right


@dataclass(frozen=True)
class _Monomial:
    """Term `coeff * name**exponent * ...` of the fragment.

    Attributes:
        coeff: Non-negative coefficient.
        powers: Names with their positive exponents, sorted by name.
    """

    coeff: int
    powers: tuple[tuple[str, int], ...] = ()

    @classmethod
    def of(cls, names: Iterable[str], coeff: int = 1) -> _Monomial:
        """Multiply names together.

        Args:
            names: Factors, with repetitions.
            coeff: Coefficient.

        Returns:
            The product.
        """
        counts: dict[str, int] = {}
        for name in names:
            counts[name] = counts.get(name, 0) + 1
        return cls(coeff, tuple(sorted(counts.items())))

    def value(self, model: Mapping[str, int]) -> int:
        """Evaluate the term at a point.

        Args:
            model: Value of every name.

        Returns:
            The exact value.
        """
        value = self.coeff
        for name, exponent in self.powers:
            for _ in range(exponent):
                value *= model[name]
        return value

    def expand(self, definitions: Mapping[str, _Monomial]) -> _Monomial:
        """Replace defined `p:k` names by their products.

        Args:
            definitions: Product of every defined name.

        Returns:
            The same term without defined names.
        """
        coeff = self.coeff
        factors: list[str] = []
        for name, exponent in self.powers:
            if name in definitions:
                inner = definitions[name].expand(definitions)
                coeff *= inner.coeff**exponent
                factors.extend(factor for factor, count in inner.powers for _ in range(count * exponent))
            else:
                factors.extend([name] * exponent)
        return _Monomial.of(factors if coeff else (), coeff)


class _Fact(ABC):
    """A formula over the literals of the fragment, with a meaning that does not go through Z3."""

    @abstractmethod
    def holds(self, model: Mapping[str, int]) -> bool:
        """Evaluate the formula at a point.

        Args:
            model: Value of every name.

        Returns:
            Whether the point satisfies the formula.
        """

    @abstractmethod
    def negated(self) -> _Fact:
        """Negate the formula.

        Returns:
            A formula that holds exactly where this one does not.
        """

    @abstractmethod
    def literals(self) -> Iterator[_Comparison | _Divisibility]:
        """List the literals of the formula.

        Yields:
            Every literal, with repetitions.
        """

    @abstractmethod
    def encode(self, symbols: Mapping[str, Any], choices: _Choices) -> Any:
        """Spell the formula as a Z3 expression, in one of its many equivalent ways.

        Args:
            symbols: Z3 constant of every name.
            choices: Source of the choices between spellings.

        Returns:
            The Z3 formula.
        """


@dataclass(frozen=True)
class _Comparison(_Fact):
    """Literal `left relation right`.

    Attributes:
        left: Left monomial.
        relation: The comparison.
        right: Right monomial.
        offset: Whether orderings are always spelled with an offset of one, such as
            `left - right <= -1` for `left < right`.
        defines: Whether the literal is a definition `p:k == product`, spelled in that form only.
    """

    left: _Monomial
    relation: _Relation
    right: _Monomial
    offset: bool = False
    defines: bool = False

    def holds(self, model: Mapping[str, int]) -> bool:
        """Evaluate the literal; see `_Fact.holds`.

        Args:
            model: Value of every name.

        Returns:
            Whether the comparison is true.
        """
        return bool(_compare(self.left.value(model), self.relation, self.right.value(model)))

    def negated(self) -> _Comparison:
        """Negate the literal; see `_Fact.negated`.

        Returns:
            The opposite comparison.
        """
        return _Comparison(self.left, _NEGATED[self.relation], self.right, self.offset)

    def literals(self) -> Iterator[_Comparison | _Divisibility]:
        """List the literal itself; see `_Fact.literals`.

        Yields:
            This literal.
        """
        yield self

    def encode(self, symbols: Mapping[str, Any], choices: _Choices) -> Any:
        """Spell the comparison; see `_Fact.encode`.

        Args:
            symbols: Z3 constant of every name.
            choices: Source of the choices between spellings.

        Returns:
            The Z3 formula.
        """
        left, right = _encode_monomial(self.left, symbols, choices), _encode_monomial(self.right, symbols, choices)
        relation = self.relation
        if self.defines:
            return left == right if choices.integer(0, 1) == 0 else right == left
        if relation in _ORDERINGS and (self.offset or choices.chance(1, 4)):
            low, high = (left, right) if relation in (_Relation.LT, _Relation.LE) else (right, left)
            if relation in (_Relation.LT, _Relation.GT):
                strict: list[Callable[[], Any]] = [
                    lambda: low - high <= -1,
                    lambda: low + 1 <= high,
                    lambda: low - high + 1 <= 0,
                    lambda: high - low >= 1,
                    lambda: high - low - 1 >= 0,
                    lambda: z3.Not(low - high > -1),
                    lambda: z3.Not(high < low + 1),
                ]
                return choices.pick(strict)()
            weak: list[Callable[[], Any]] = [
                lambda: low - high < 1,
                lambda: low < high + 1,
                lambda: low - high - 1 < 0,
                lambda: high - low > -1,
                lambda: high - low + 1 > 0,
                lambda: z3.Not(low - high >= 1),
                lambda: z3.Not(high + 1 <= low),
            ]
            return choices.pick(weak)()
        plain: list[Callable[[], Any]] = [
            lambda: _compare(left, relation, right),
            lambda: _compare(right, _MIRRORED[relation], left),
            lambda: _compare(left - right, relation, 0),
            lambda: _compare(left + -1 * right, relation, 0),
            lambda: z3.Not(_compare(left, _NEGATED[relation], right)),
        ]
        return choices.pick(plain)()


@dataclass(frozen=True)
class _Divisibility(_Fact):
    """Literal `modulus | term` or its negation.

    Attributes:
        modulus: Positive modulus.
        term: Monomial with a positive coefficient and at least one name.
        positive: Whether the modulus has to divide the term.
    """

    modulus: int
    term: _Monomial
    positive: bool

    def holds(self, model: Mapping[str, int]) -> bool:
        """Evaluate the literal; see `_Fact.holds`.

        Args:
            model: Value of every name.

        Returns:
            Whether the divisibility is as stated.
        """
        return (self.term.value(model) % self.modulus == 0) is self.positive

    def negated(self) -> _Divisibility:
        """Negate the literal; see `_Fact.negated`.

        Returns:
            The opposite divisibility.
        """
        return _Divisibility(self.modulus, self.term, not self.positive)

    def literals(self) -> Iterator[_Comparison | _Divisibility]:
        """List the literal itself; see `_Fact.literals`.

        Yields:
            This literal.
        """
        yield self

    def encode(self, symbols: Mapping[str, Any], choices: _Choices) -> Any:
        """Spell the divisibility; see `_Fact.encode`.

        Args:
            symbols: Z3 constant of every name.
            choices: Source of the choices between spellings.

        Returns:
            The Z3 formula.
        """
        dividend = _encode_monomial(self.term, symbols, choices)
        if choices.chance(1, 8):
            dividend = -dividend
        remainder = dividend % self.modulus
        if choices.chance(1, 4):
            return z3.Not(remainder != 0) if self.positive else z3.Not(remainder == 0)
        if choices.chance(1, 4):
            return 0 == remainder if self.positive else z3.Distinct(z3.IntVal(0, remainder.ctx), remainder)
        return remainder == 0 if self.positive else remainder != 0


class _Connective(StrEnum):
    """Boolean connective of a compound formula."""

    NOT = "not"
    AND = "and"
    OR = "or"
    IMPLIES = "implies"
    IFF = "iff"
    XOR = "xor"
    ITE = "ite"


@dataclass(frozen=True)
class _Compound(_Fact):
    """Boolean combination of formulas.

    Attributes:
        connective: The connective.
        parts: One part for `NOT`, two for `IMPLIES`, `IFF` and `XOR`, three for `ITE`, any number
            from one for `AND` and `OR`.
    """

    connective: _Connective
    parts: tuple[_Fact, ...]

    def holds(self, model: Mapping[str, int]) -> bool:
        """Evaluate the combination; see `_Fact.holds`.

        Args:
            model: Value of every name.

        Returns:
            Its truth value.
        """
        truth = [part.holds(model) for part in self.parts]
        if self.connective is _Connective.NOT:
            return not truth[0]
        if self.connective is _Connective.AND:
            return all(truth)
        if self.connective is _Connective.OR:
            return any(truth)
        if self.connective is _Connective.IMPLIES:
            return truth[1] if truth[0] else True
        if self.connective is _Connective.IFF:
            return truth[0] is truth[1]
        if self.connective is _Connective.XOR:
            return truth[0] is not truth[1]
        return truth[1] if truth[0] else truth[2]

    def negated(self) -> _Fact:
        """Negate the combination; see `_Fact.negated`.

        Returns:
            The part of a negation, else the negation.
        """
        return self.parts[0] if self.connective is _Connective.NOT else _Compound(_Connective.NOT, (self,))

    def literals(self) -> Iterator[_Comparison | _Divisibility]:
        """List the literals of all parts; see `_Fact.literals`.

        Yields:
            Every literal.
        """
        for part in self.parts:
            yield from part.literals()

    def encode(self, symbols: Mapping[str, Any], choices: _Choices) -> Any:
        """Spell the combination; see `_Fact.encode`.

        Args:
            symbols: Z3 constant of every name.
            choices: Source of the choices between spellings.

        Returns:
            The Z3 formula.
        """
        parts = [part.encode(symbols, choices) for part in self.parts]
        if self.connective is _Connective.NOT:
            return z3.Not(parts[0])
        if self.connective is _Connective.AND:
            return z3.And(parts)
        if self.connective is _Connective.OR:
            return z3.Or(parts)
        if self.connective is _Connective.IMPLIES:
            return z3.Implies(*parts)
        if self.connective is _Connective.IFF:
            return parts[0] == parts[1]
        if self.connective is _Connective.XOR:
            return z3.Xor(*parts)
        return z3.If(*parts)


def _encode_monomial(term: _Monomial, symbols: Mapping[str, Any], choices: _Choices) -> Any:
    """Spell a monomial as a Z3 term.

    Args:
        term: The monomial.
        symbols: Z3 constant of every name.
        choices: Source of the choices between spellings.

    Returns:
        A Z3 term: a numeral, a name, or nested, flat or power products.
    """
    context = next(iter(symbols.values())).ctx
    if not term.powers:
        return z3.IntVal(term.coeff, context)
    factors = [symbols[name] for name, exponent in term.powers for _ in range(exponent)]
    if len(factors) == 1 and term.coeff == 1:
        return factors[0]
    style = choices.integer(0, 5)
    if style == 1:
        factors.reverse()
    elif style == 2:
        factors = [symbols[name] ** exponent if exponent > 1 else symbols[name] for name, exponent in term.powers]
    if style == 3 and term.coeff == 2:
        half = math.prod(factors[1:], start=factors[0])
        return half + half
    if term.coeff != 1:
        factors.insert(len(factors) if style == 1 else 0, z3.IntVal(term.coeff, context))
    if style == 4 and len(factors) > 1:
        return z3.Product(factors)
    if style == 5 and len(factors) > 2:
        return factors[0] * math.prod(factors[2:], start=factors[1])
    return math.prod(factors[1:], start=factors[0])


# --------------------------------------------------------------------------------------------
# Choices: one interface for seeds and for Hypothesis
# --------------------------------------------------------------------------------------------


class _Choices(ABC):
    """Source of random choices; smaller integers are simpler, so that Hypothesis can shrink."""

    @abstractmethod
    def integer(self, low: int, high: int) -> int:
        """Choose an integer.

        Args:
            low: Smallest value.
            high: Largest value.

        Returns:
            An integer in `low..high`.
        """

    def pick(self, options: Sequence[_T]) -> _T:
        """Choose one option.

        Args:
            options: The options, simplest first.

        Returns:
            One of them.
        """
        return options[self.integer(0, len(options) - 1)]

    def chance(self, count: int, out_of: int) -> bool:
        """Say yes with a given frequency.

        Args:
            count: Number of cases that say yes.
            out_of: Number of cases.

        Returns:
            `True` in `count` of `out_of` cases; the simplest choice is `False`.
        """
        return self.integer(0, out_of - 1) >= out_of - count

    def sample(self, options: Sequence[_T], count: int) -> list[_T]:
        """Choose different options.

        Args:
            options: The options.
            count: Number of options to choose, at most `len(options)`.

        Returns:
            The chosen options in random order.
        """
        left = list(options)
        return [left.pop(self.integer(0, len(left) - 1)) for _ in range(count)]


class _SeededChoices(_Choices):
    """Choices of a seeded `random.Random`, the same on every platform and in every process."""

    def __init__(self, seed: str) -> None:
        """Start the generator.

        Args:
            seed: Text that fixes every choice.
        """
        self._random = random.Random(seed)

    def integer(self, low: int, high: int) -> int:
        """Choose an integer; see `_Choices.integer`.

        Args:
            low: Smallest value.
            high: Largest value.

        Returns:
            An integer in `low..high`.
        """
        return self._random.randint(low, high)


class _DrawnChoices(_Choices):
    """Choices Hypothesis draws, so that it can shrink and replay a query."""

    def __init__(self, draw: st.DrawFn) -> None:
        """Keep the draw function of a composite strategy.

        Args:
            draw: The function.
        """
        self._draw = draw

    def integer(self, low: int, high: int) -> int:
        """Choose an integer; see `_Choices.integer`.

        Args:
            low: Smallest value.
            high: Largest value.

        Returns:
            An integer in `low..high`.
        """
        return low if low == high else self._draw(st.integers(low, high))


# --------------------------------------------------------------------------------------------
# Queries
# --------------------------------------------------------------------------------------------


class Family(StrEnum):
    """Families of generated queries, each about one step of the decision procedure."""

    EQUALITIES = "equalities"
    """One to three product equalities that share names, with an occasional ordering (generators)."""
    TIGHT_PAIRS = "tight_pairs"
    """Non-strict bounds that force equality: opposite pairs, cycles, corners (tight faces)."""
    PRIME_UPPER_BOUNDS = "prime_upper_bounds"
    """`d` does not divide, with an absolute window on a name (slices of `H_p`, coprimality)."""
    RATIO_WINDOWS = "ratio_windows"
    """Unbounded names, a narrow window on a ratio and coprimality (rays and rounding)."""
    SEVERAL_PRIMES = "several_primes"
    """Divisibility and its negation at several primes at once, composite moduli included."""
    ZERO_VALUES = "zero_values"
    """Names that may be zero, products equal to zero, coefficients that are zero (Phase 0)."""
    CONSTANT_DISEQUALITIES = "constant_disequalities"
    """Equalities and disequalities with constants and no ordering (the joint prime query)."""
    STRICT_OFFSETS = "strict_offsets"
    """Orderings spelled with an offset of one, such as `x*y - z <= -1` (normalisation)."""
    SPLIT_PRODUCTS = "split_products"
    """Names `p:k` defined as products and used in place of them (inlining)."""
    BOOLEAN = "boolean"
    """Nested `or`, `and`, `not`, `implies` and `iff` over all literals (case splits)."""
    RARE_CONNECTIVES = "rare_connectives"
    """As `BOOLEAN`, with `xor`, Boolean `ite` and Boolean `distinct` too."""
    LARGE_CONSTANTS = "large_constants"
    """Constants of 30 to 400 bits that are products of a few primes."""
    PLANTED_LARGE = "planted_large"
    """Satisfiable queries whose solutions are large, up to tens of thousands of bits."""
    KNOWN_UNSAT = "known_unsat"
    """Queries that are unsatisfiable by a short argument, at any size."""
    MIXED = "mixed"
    """All kinds of literals together."""


@dataclass(frozen=True, eq=False, repr=False)
class MdoQuery:
    """One generated `QF_MDO` query.

    Attributes:
        family: Family the query comes from.
        seed: Seed that gives it, or `None` if Hypothesis drew it.
        assertions: Z3 assertions of one context; every name that no `p:k` definition computes has
            an explicit lower bound of zero or more among them.
        names: All free names, `p:k` names included.
        box: Upper bound of every name that is not a defined `p:k`, implied by the assertions, or
            `None` if some name has none. `brute_force(assertions, box) is None` is then a proof
            of unsatisfiability.
        planted: A solution the query was built around, or `None`.
        expected: Verdict known from the construction, or `None`.
        facts: The formulas before their spelling in Z3, for `holds`.
    """

    family: Family
    seed: int | None
    assertions: tuple[Any, ...]
    names: tuple[str, ...]
    box: Mapping[str, int] | None
    planted: Mapping[str, int] | None
    expected: Verdict | None
    facts: tuple[_Fact, ...]

    def holds(self, model: Mapping[str, int]) -> bool:
        """Evaluate the query from its literals, without its Z3 spelling.

        Args:
            model: Value of every name.

        Returns:
            Whether the point satisfies the query.
        """
        return all(fact.holds(model) for fact in self.facts)

    def in_context(self, context: Any) -> tuple[Any, ...]:
        """Copy the assertions into another Z3 context.

        Args:
            context: The target context.

        Returns:
            The copied assertions.
        """
        return tuple(assertion.translate(context) for assertion in self.assertions)

    def __repr__(self) -> str:
        """Describe the query so that a failing test can be replayed.

        Returns:
            The family, the seed, what is known about the answer, and the assertions in SMT-LIB.
        """
        known = {name: _short(value) for name, value in self.planted.items()} if self.planted else None
        head = f"MdoQuery(family={self.family}, seed={self.seed}, box={self.box}, planted={known}"
        body = "\n".join(f"  (assert {assertion.sexpr()})" for assertion in self.assertions)
        return f"{head}, expected={self.expected})\n{body}"


def _short(value: int) -> str:
    """Write an integer, or only its size when it is large.

    Args:
        value: The integer.

    Returns:
        Its decimal text up to 128 bits, else its number of bits.
    """
    return str(value) if value.bit_length() <= 128 else f"<{value.bit_length()} bits>"


_SMALL_PRIMES = (2, 3, 5, 7)
_FACTORABLE_PRIMES = (2, 3, 5, 7, 11, 13, 101, 997, 10_007, 1_000_003)
"""Primes of the large constants: a solver has to factor every constant, so none is hard to factor."""


class _Draft:
    """A query under construction.

    Attributes:
        choices: Source of the random choices.
        floors: Lower bound of every name that is not a `p:k`.
        caps: Upper bounds that become assertions.
        implied_caps: Upper bounds other assertions imply.
        definitions: Product of every `p:k` name.
        facts: Formulas other than bounds and definitions.
        planted: Solution the query is built around, or `None`.
        expected: Verdict known from the construction, or `None`.
    """

    def __init__(self, choices: _Choices) -> None:
        """Start an empty query.

        Args:
            choices: Source of the random choices.
        """
        self.choices = choices
        self.floors: dict[str, int] = {}
        self.caps: dict[str, int] = {}
        self.implied_caps: dict[str, int] = {}
        self.definitions: dict[str, _Monomial] = {}
        self.facts: list[_Fact] = []
        self.planted: dict[str, int] | None = None
        self.expected: Verdict | None = None

    def plant(self, count: int, out_of: int) -> None:
        """Build the query around a solution, with a given frequency; call it before `names`.

        Args:
            count: Number of cases with a solution.
            out_of: Number of cases.
        """
        if self.choices.chance(count, out_of):
            self.planted = {}

    def names(self, count: int, floors: Sequence[int] = (1, 0, 2, 1), spread: int = 12) -> list[str]:
        """Add names with a lower bound.

        Args:
            count: Number of names.
            floors: Lower bounds to choose from.
            spread: Largest distance of a planted value from the lower bound.

        Returns:
            The new names.
        """
        prefix = "v:" if self.choices.chance(1, 4) else ""
        fresh = [f"{prefix}{letter}" for letter in "abcdefgh"[len(self.floors) : len(self.floors) + count]]
        for name in fresh:
            self.floors[name] = self.choices.pick(floors)
            if self.planted is not None:
                self.planted[name] = self.floors[name] + self.choices.integer(0, spread)
        return fresh

    def cap(self, names: Iterable[str], low: int, high: int) -> None:
        """Bound names above, never below a planted value.

        Args:
            names: The names.
            low: Smallest bound.
            high: Largest bound.
        """
        for name in names:
            bound = self.choices.integer(low, high)
            self.caps[name] = bound if self.planted is None else max(bound, self.planted[name])

    def maybe_cap(self, names: Sequence[str]) -> None:
        """Bound all names above in half of the queries, so that a search decides them.

        Args:
            names: The names.
        """
        if self.choices.chance(1, 2):
            high = {1: 200, 2: 60, 3: 30}.get(len(names), 12)
            self.cap(names, max(3, high // 3), high)

    def define(self, term: _Monomial) -> str:
        """Add a name `p:k` for a product.

        Args:
            term: The product.

        Returns:
            The new name.
        """
        name = f"p:{len(self.definitions)}"
        self.definitions[name] = term
        if self.planted is not None:
            self.planted[name] = term.value(self.planted)
        return name

    def term(self, names: Sequence[str], low: int, high: int, coeffs: Sequence[int] = (1,)) -> _Monomial:
        """Draw a monomial.

        Args:
            names: Names to choose factors from, with repetition.
            low: Smallest degree.
            high: Largest degree.
            coeffs: Coefficients to choose from.

        Returns:
            The monomial.
        """
        degree = self.choices.integer(low, high)
        return _Monomial.of([self.choices.pick(names) for _ in range(degree)], self.choices.pick(coeffs))

    def fitted(self, fact: _Fact) -> _Fact:
        """Change a formula that is false at the planted solution into one that is true there.

        An equality keeps its shape: its sides are scaled, since its negation is a weak constraint.

        Args:
            fact: The formula.

        Returns:
            A formula that holds at the planted solution, or `fact` if nothing is planted.
        """
        if self.planted is None or fact.holds(self.planted):
            return fact
        if isinstance(fact, _Comparison) and fact.relation is _Relation.EQ:
            left, right = fact.left.value(self.planted), fact.right.value(self.planted)
            if left and right:
                common = math.gcd(left, right)
                return _Comparison(
                    _Monomial(fact.left.coeff * (right // common), fact.left.powers),
                    _Relation.EQ,
                    _Monomial(fact.right.coeff * (left // common), fact.right.powers),
                )
        return fact.negated()

    def add(self, fact: _Fact) -> None:
        """Assert a formula, fitted to the planted solution.

        Args:
            fact: The formula.
        """
        self.facts.append(self.fitted(fact))

    def literal(self, names: Sequence[str], constant: int = 40) -> _Fact:
        """Draw a literal of any kind.

        Args:
            names: Names to use.
            constant: Largest constant.

        Returns:
            The literal.
        """
        choices = self.choices
        kind = choices.integer(0, 7)
        if kind == 0:
            return _Comparison(self.term(names, 1, 3, (1, 1, 1, 2, 3)), _Relation.EQ, self.term(names, 1, 2))
        if kind == 1:
            return _Comparison(self.term(names, 1, 2), _Relation.EQ, _Monomial(choices.integer(0, constant)))
        if kind == 2:
            relation = choices.pick(_ORDERINGS)
            return _Comparison(self.term(names, 1, 2), relation, _Monomial(choices.integer(0, constant)))
        if kind == 3:
            relation = choices.pick(_ORDERINGS)
            coeffs = (1, 1, 2, 3, 5)
            return _Comparison(self.term(names, 1, 2, coeffs), relation, self.term(names, 1, 2, coeffs))
        if kind == 4:
            return _Comparison(self.term(names, 1, 2), _Relation.NE, _Monomial(choices.integer(0, constant)))
        if kind == 5:
            return _Comparison(self.term(names, 1, 2), _Relation.NE, self.term(names, 1, 2, (1, 1, 2)))
        return self.divisibility(names, positive=kind == 6)

    def divisibility(self, names: Sequence[str], *, positive: bool) -> _Divisibility:
        """Draw a divisibility literal.

        Args:
            names: Names to use.
            positive: Whether the modulus has to divide.

        Returns:
            The literal.
        """
        modulus = self.choices.pick((2, 3, 4, 5, 6, 8, 9, 12, 7, 30))
        # A coefficient that shares a factor with the modulus lowers the exponents asked of the names.
        shared = [divisor for divisor in range(2, modulus + 1) if modulus % divisor == 0]
        coeffs = shared if self.choices.chance(1, 3) else (1, 1, 1, 2, 3)
        return _Divisibility(modulus, self.term(names, 1, 2, coeffs), positive)

    def extras(self, names: Sequence[str], high: int) -> None:
        """Assert a few random literals.

        Args:
            names: Names to use.
            high: Largest number of literals.
        """
        for _ in range(self.choices.integer(0, high)):
            self.add(self.literal(names))

    def _is_nonlinear(self, literal: _Comparison | _Divisibility) -> bool:
        """Say whether a literal surely is a product literal, not a linear or a trivial one.

        Args:
            literal: The literal.

        Returns:
            `True` only if it holds a product that neither cancels nor follows from the signs.
        """
        if isinstance(literal, _Divisibility):
            return sum(count for _, count in literal.term.expand(self.definitions).powers) >= 2
        left, right = literal.left.expand(self.definitions), literal.right.expand(self.definitions)
        relation = literal.relation
        if left.powers == right.powers:
            return False
        if not left.powers:
            left, right, relation = right, left, _MIRRORED[relation]
        if max(sum(count for _, count in side.powers) for side in (left, right)) < 2:
            return False
        return bool(right.powers) or right.coeff > 0 or relation not in (_Relation.GE, _Relation.LT)

    def _bound(self, name: str, relation: _Relation, value: int) -> _Comparison:
        """State a bound of one name.

        Args:
            name: The name.
            relation: The comparison.
            value: The bound.

        Returns:
            The literal.
        """
        return _Comparison(_Monomial.of([name]), relation, _Monomial(value))

    def finish(self, family: Family, seed: int | None, context: Any) -> MdoQuery:
        """Spell the query in Z3.

        Args:
            family: Family of the query.
            seed: Seed of the query, or `None`.
            context: Z3 context of the assertions, or `None` for the main one.

        Returns:
            The finished query.
        """
        choices = self.choices
        defined = [
            _Comparison(_Monomial.of([name]), _Relation.EQ, term, defines=True)
            for name, term in self.definitions.items()
        ]
        if not any(self._is_nonlinear(literal) for fact in self.facts for literal in fact.literals()):
            # A query of linear literals belongs to another fragment.
            free = list(self.floors)
            anchor = _Comparison(
                _Monomial.of([free[0], free[-1]]),
                # An ordering would take the query out of the steps this family is about.
                _Relation.NE if family is Family.CONSTANT_DISEQUALITIES else choices.pick((_Relation.LE, _Relation.GE)),
                _Monomial(choices.integer(1, 30)),
            )
            if self.expected is None:
                self.add(anchor)
            else:
                self.facts.append(anchor)
        facts: list[_Fact] = [self._bound(name, _Relation.GE, floor) for name, floor in self.floors.items()]
        facts += [self._bound(name, _Relation.LE, bound) for name, bound in self.caps.items()]
        if defined and choices.chance(1, 2) or self._equates_split_names():
            facts += [self._bound(name, _Relation.GE, 0) for name in self.definitions]
        facts += [*defined, *self.facts]
        # The order of the assertions must not matter to a solver.
        turn = choices.integer(0, len(facts) - 1)
        facts = facts[turn:] + facts[:turn]
        names = (*self.floors, *self.definitions)
        symbols = {name: z3.Int(name, context) for name in names}
        assertions = tuple(fact.encode(symbols, choices) for fact in facts)
        box = {**self.implied_caps, **self.caps}
        return MdoQuery(
            family=family,
            seed=seed,
            assertions=assertions,
            names=names,
            box=box if box.keys() >= self.floors.keys() else None,
            planted=self.planted,
            expected=Verdict.SAT if self.planted is not None else self.expected,
            facts=tuple(facts),
        )

    def _equates_split_names(self) -> bool:
        """Say whether an assertion equates a bare `p:k` name with a term other than its product.

        A reader may take such an equality for the definition of `p:k`, for example `p:0 == p:1`
        when `p:1` was defined as `p:0`. Another `p:k` is then left without a definition, and the
        fragment asks for an explicit lower bound of every name that has none.

        Returns:
            Whether there is one.
        """
        sides = list(self.definitions.values())
        for fact in self.facts:
            if isinstance(fact, _Comparison) and fact.relation is _Relation.EQ:
                sides += [fact.left, fact.right]
        return any(side == _Monomial.of([name]) for side in sides for name in self.definitions)


# --------------------------------------------------------------------------------------------
# The families
# --------------------------------------------------------------------------------------------


def _reshape(names: Sequence[str]) -> _Comparison:
    """State that the product of the first half of some names is that of the second half.

    Args:
        names: Two names or more.

    Returns:
        The equality, such as `a * b == c * d`.
    """
    half = (len(names) + 1) // 2
    return _Comparison(_Monomial.of(names[:half]), _Relation.EQ, _Monomial.of(names[half:]))


def _equalities(draft: _Draft) -> None:
    """Fill a draft of `Family.EQUALITIES`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    draft.plant(1, 3)
    names = draft.names(choices.integer(3, 5))
    if choices.chance(1, 2):
        draft.add(_reshape(choices.sample(names, choices.integer(3, len(names)))))
    for _ in range(choices.integer(1, 3)):
        left = draft.term(names, 1, 3, (1, 1, 1, 2, 6))
        right = draft.term(names, 1, 3, (1, 1, 1, 3, 4))
        draft.add(_Comparison(left, _Relation.EQ, right))
    draft.extras(names, 2)
    draft.maybe_cap(names)


def _tight_pairs(draft: _Draft) -> None:
    """Fill a draft of `Family.TIGHT_PAIRS`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    shape = choices.integer(0, 5)
    names = draft.names(4 if shape == 5 else choices.integer(2, 4), floors=(1, 1, 0, 2))
    weak = (_Relation.LE, _Relation.GE)
    if shape == 0:
        # `x*y <= 6, x*y >= 6`; a square may have no root, as in `x*x <= 5, x*x >= 5`.
        term = draft.term(names, 1, 3)
        value = _Monomial(choices.integer(1, 40))
        draft.facts += [_Comparison(term, relation, value) for relation in weak]
    elif shape == 1:
        left, right = draft.term(names, 1, 2, (1, 1, 2, 3)), draft.term(names, 1, 2, (1, 1, 2, 3))
        draft.facts += [_Comparison(left, relation, right) for relation in weak]
    elif shape == 2:
        # A cycle `t0 <= t1 <= ... <= t0`, in which no two literals are opposite.
        terms = [draft.term(names, 1, 2) for _ in range(choices.integer(3, 4))]
        draft.facts += [
            _Comparison(low, _Relation.LE, high) for low, high in zip(terms, terms[1:] + terms[:1], strict=True)
        ]
    elif shape == 3:
        # The corner of a box: `x >= 2, y >= 3, x*y <= 6` leaves one point.
        corner = [choices.integer(1, 6) for _ in names]
        draft.facts += [
            _Comparison(_Monomial.of([name]), _Relation.GE, _Monomial(value))
            for name, value in zip(names, corner, strict=True)
        ]
        limit = math.prod(corner) - (1 if choices.chance(1, 5) else 0)
        draft.facts.append(_Comparison(_Monomial.of(names), _Relation.LE, _Monomial(limit)))
    elif shape == 4:
        # `x <= z, y <= z, x*y >= z*z` forces `x == y == z`.
        top = names[-1]
        others = names[:-1]
        draft.facts += [_Comparison(_Monomial.of([name]), _Relation.LE, _Monomial.of([top])) for name in others]
        draft.facts.append(_Comparison(_Monomial.of(others), _Relation.GE, _Monomial.of([top] * len(others))))
    else:
        # Tight only together with an equality: `a*b == c*d, a <= c, b <= d`.
        relation = choices.pick(weak)
        draft.facts += [
            _reshape(names),
            _Comparison(_Monomial.of([names[0]]), relation, _Monomial.of([names[2]])),
            _Comparison(_Monomial.of([names[1]]), relation, _Monomial.of([names[3]])),
        ]
    if choices.chance(1, 2):
        # The bound on a prime has to survive when an ordering becomes an equality.
        draft.add(draft.divisibility(names, positive=False))
    draft.extras(names, 1)
    draft.maybe_cap(names)


def _prime_upper_bounds(draft: _Draft) -> None:
    """Fill a draft of `Family.PRIME_UPPER_BOUNDS`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    if choices.chance(1, 3):
        _last_survivor(draft)
        return
    draft.plant(1, 4)
    names = draft.names(choices.integer(2, 4), floors=(1, 1, 1, 0))
    if len(names) == 2:
        draft.add(_Comparison(_Monomial.of([names[0]] * 2), _Relation.EQ, draft.term(names, 2, 3, (1, 2, 3))))
    else:
        draft.add(_reshape(names))
    target = names[0]
    for modulus in choices.sample((4, 3, 2, 8, 9, 5, 6, 12), choices.integer(1, 3)):
        term = _Monomial.of([target]) if choices.chance(2, 3) else draft.term(names, 1, 2)
        draft.add(_Divisibility(modulus, term, False))
    low = choices.integer(2, 24)
    if draft.planted is not None:
        low = max(0, draft.planted[target] - choices.integer(0, 3))
    draft.add(_Comparison(_Monomial.of([target]), _Relation.GE, _Monomial(low)))
    draft.add(_Comparison(_Monomial.of([target]), _Relation.LE, _Monomial(low + choices.integer(0, 4))))
    draft.extras(names, 1)
    draft.maybe_cap(names)


def _last_survivor(draft: _Draft) -> None:
    """Leave a name one value of a window, a multiple of a prime that has an upper bound.

    For example `a*b == c*d, 4 !| a, 3 !| a, 8 <= a <= 10` leaves `a == 10`. The exponent of 2 in `a`
    is then 1, although the equality alone never asks for it: a base point that is minimal without
    regard to the bounded exponents does not reach the solution.

    Args:
        draft: The draft, still empty.
    """
    choices = draft.choices
    count = choices.integer(3, 4)
    value = choices.integer(6, 60)
    low, high = value - choices.integer(0, 2), value + choices.integer(0, 2)
    factor = choices.integer(1, 3)
    draft.planted = {}
    names = draft.names(count, floors=(1,))
    target = _Monomial.of([names[0]])
    point = (value, factor, value, factor) if count == 4 else (value, factor, value * factor)
    draft.planted.update(zip(names, point, strict=True))
    draft.add(_reshape(names))
    draft.add(_Comparison(target, _Relation.GE, _Monomial(low)))
    draft.add(_Comparison(target, _Relation.LE, _Monomial(high)))
    for other in range(low, high + 1):
        if other != value:
            excluded = [divisor for divisor in range(2, other + 1) if other % divisor == 0 and value % divisor]
            draft.add(_Divisibility(choices.pick(excluded), target, False))
    for prime in range(2, value + 1):
        if value % prime == 0 and all(prime % smaller for smaller in range(2, prime)):
            power = prime
            while value % power == 0:
                power *= prime
            draft.add(_Divisibility(power, target, False))
    draft.maybe_cap(names)


def _ratio_windows(draft: _Draft) -> None:
    """Fill a draft of `Family.RATIO_WINDOWS`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    names = draft.names(choices.integer(2, 4), floors=(1,))
    if len(names) > 2:
        draft.add(_reshape(names))
    top, bottom = draft.term(names[:1], 1, 2), draft.term(names[1:], 1, 2)
    # over/under < top/bottom < over/under + 1/(under * scale)
    over, under, scale = choices.integer(1, 12), choices.integer(1, 12), choices.integer(1, 8)
    above = _Relation.GT if choices.chance(3, 4) else _Relation.GE
    draft.add(_Comparison(_Monomial(under, top.powers), above, _Monomial(over, bottom.powers)))
    draft.add(
        _Comparison(
            _Monomial(under * scale, top.powers), _Relation.LT, _Monomial(over * scale + 1, bottom.powers)
        )
    )
    for name in choices.sample(names, choices.integer(1, 2)):
        draft.add(_Divisibility(choices.pick((2, 3, 5, 6, 10)), _Monomial.of([name]), False))
    if choices.chance(1, 3):
        draft.add(draft.divisibility(names, positive=True))


def _several_primes(draft: _Draft) -> None:
    """Fill a draft of `Family.SEVERAL_PRIMES`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    draft.plant(1, 4)
    names = draft.names(choices.integer(2, 4), floors=(1, 1, 1, 0, 2))
    if choices.chance(3, 4):
        coeffs = (1, 6, 10, 15, 12)
        draft.add(_Comparison(draft.term(names, 2, 3), _Relation.EQ, draft.term(names, 1, 2, coeffs)))
    for prime in choices.sample(_SMALL_PRIMES, choices.integer(2, 4)):
        power = prime ** choices.integer(1, 2)
        draft.add(_Divisibility(power, draft.term(names, 1, 2, (1, 1, 2, 3)), choices.chance(1, 2)))
    if choices.chance(1, 2):
        draft.add(_Divisibility(choices.pick((6, 12, 30, 36, 60)), draft.term(names, 1, 2), choices.chance(1, 3)))
    if choices.chance(1, 3):
        # `6 !| t` with `2 | t`: the first prime of the modulus is no witness.
        powers = choices.sample((2, 3, 4, 5, 9), 2)
        term = draft.term(names, 1, 2)
        draft.add(_Divisibility(math.lcm(*powers), term, False))
        draft.add(_Divisibility(powers[0], term, True))
    if choices.chance(1, 2):
        draft.add(_Comparison(draft.term(names, 1, 2), choices.pick(_ORDERINGS), draft.term(names, 1, 2)))
    draft.maybe_cap(names)


def _zero_values(draft: _Draft) -> None:
    """Fill a draft of `Family.ZERO_VALUES`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    names = draft.names(choices.integer(2, 4), floors=(0, 0, 0, 0, 0, 1))
    zero = _Monomial(0)
    for _ in range(choices.integer(2, 4)):
        shape = choices.integer(0, 6)
        if shape == 0:
            draft.add(_Comparison(draft.term(names, 1, 3), _Relation.EQ, zero))
        elif shape == 1:
            draft.add(_Comparison(draft.term(names, 1, 3), choices.pick((_Relation.NE, _Relation.GT)), zero))
        elif shape == 2:
            # `x*y == x*z` holds for every `y, z` once `x == 0`.
            shared = choices.pick(names)
            sides = [_Monomial.of([shared, choices.pick(names)], choices.pick((1, 1, 2, 3))) for _ in range(2)]
            draft.add(_Comparison(sides[0], _Relation.EQ, sides[1]))
        elif shape == 3:
            draft.add(_Comparison(draft.term(names, 1, 2), choices.pick(_ORDERINGS), draft.term(names, 1, 2)))
        elif shape == 4:
            draft.add(draft.divisibility(names, positive=choices.chance(1, 2)))
        elif shape == 5:
            relation = choices.pick(tuple(_Relation))
            draft.add(_Comparison(_Monomial(0, draft.term(names, 1, 2).powers), relation, draft.term(names, 1, 2)))
        else:
            draft.add(_Comparison(draft.term(names, 1, 2), choices.pick((_Relation.LE, _Relation.LT)),
                                  _Monomial(choices.integer(0, 2))))
    draft.maybe_cap(names)


def _constant_disequalities(draft: _Draft) -> None:
    """Fill a draft of `Family.CONSTANT_DISEQUALITIES`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    names = draft.names(choices.integer(2, 4), floors=(1, 1, 1, 0))
    if choices.chance(1, 4):
        # No prime of a constant can tell the sides apart, so a solution needs further primes.
        if len(names) > 2 and choices.chance(1, 2):
            draft.add(_reshape(names))
        for prime in choices.sample(_SMALL_PRIMES, choices.integer(1, 2)):
            draft.add(_Divisibility(prime, _Monomial.of(names), False))
        for _ in range(choices.integer(1, 4)):
            other = draft.term(names, 0, 1)
            draft.add(_Comparison(draft.term(names, 1, 2), _Relation.NE, other))
        return
    if choices.chance(2, 3):
        # `x*y == 12` with some or all of the divisors of 12 excluded.
        product = choices.sample(names, choices.integer(2, min(3, len(names))))
        value = choices.pick((4, 6, 8, 12, 16, 24, 27, 30, 36))
        draft.add(_Comparison(_Monomial.of(product), _Relation.EQ, _Monomial(value)))
        draft.implied_caps.update(dict.fromkeys(product, value))
        divisors = [divisor for divisor in range(1, value + 1) if value % divisor == 0]
        kept = choices.pick((1, 0, 2, len(divisors) - 1))
        for divisor in choices.sample(divisors, len(divisors) - kept):
            draft.add(_Comparison(_Monomial.of([product[0]]), _Relation.NE, _Monomial(divisor)))
        if choices.chance(1, 2):
            # Always true, and only a prime that no other constant holds shows it when the name is one.
            draft.add(_Comparison(_Monomial.of([product[0]]), _Relation.NE, _Monomial(choices.pick((5, 7, 35)))))
    if len(names) > 2 and choices.chance(2, 3):
        draft.add(_Comparison(draft.term(names, 1, 2), _Relation.EQ, draft.term(names, 1, 2, (1, 1, 2, 6))))
    for _ in range(choices.integer(1, 3)):
        if choices.chance(1, 3):
            draft.add(_Comparison(draft.term(names, 1, 2), _Relation.NE, draft.term(names, 1, 2, (1, 2, 3))))
        else:
            draft.add(_Comparison(draft.term(names, 1, 3), _Relation.NE, _Monomial(choices.integer(0, 36))))
    if choices.chance(1, 3):
        draft.add(draft.divisibility(names, positive=choices.chance(1, 2)))


def _strict_offsets(draft: _Draft) -> None:
    """Fill a draft of `Family.STRICT_OFFSETS`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    draft.plant(1, 4)
    names = draft.names(choices.integer(2, 4))
    for _ in range(choices.integer(2, 4)):
        left = draft.term(names, 1, 2, (1, 1, 2, 3))
        right = draft.term(names, 1, 2, (1, 1, 2, 3)) if choices.chance(2, 3) else _Monomial(choices.integer(0, 30))
        draft.add(_Comparison(left, choices.pick(_ORDERINGS), right, offset=True))
    draft.extras(names, 1)
    draft.maybe_cap(names)


def _split_products(draft: _Draft) -> None:
    """Fill a draft of `Family.SPLIT_PRODUCTS`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    draft.plant(1, 3)
    names = draft.names(choices.integer(2, 4))
    splits: list[str] = []
    for _ in range(choices.integer(1, 3)):
        # Later products may use earlier ones, as in `p:1 == p:0 * c`.
        splits.append(draft.define(draft.term([*splits, *names], 1 if splits else 2, 2, (1, 1, 1, 2))))
    for _ in range(choices.integer(1, 3)):
        draft.add(draft.literal([choices.pick(splits), *names]))
    if choices.chance(1, 4):
        # A second product for a name that already has one.
        draft.add(_Comparison(_Monomial.of([choices.pick(splits)]), _Relation.EQ, draft.term(names, 1, 2)))
    if choices.chance(1, 2):
        draft.add(_Comparison(_Monomial.of([splits[-1]]), choices.pick(_ORDERINGS), draft.term(names, 1, 2)))
    draft.maybe_cap(names)


def _tree(draft: _Draft, names: Sequence[str], depth: int, connectives: Sequence[_Connective]) -> _Fact:
    """Draw a Boolean combination of literals.

    Args:
        draft: The draft.
        names: Names to use.
        depth: Largest depth; zero gives a literal.
        connectives: Connectives to choose from.

    Returns:
        The formula.
    """
    choices = draft.choices
    if depth == 0:
        return draft.literal(names, 20)
    connective = choices.pick(connectives)
    if connective is _Connective.NOT:
        count = 1
    elif connective in (_Connective.AND, _Connective.OR):
        count = choices.integer(1, 3)
    else:
        count = 3 if connective is _Connective.ITE else 2
    depths = [0 if choices.chance(1, 5) else depth - 1 for _ in range(count)]
    return _Compound(connective, tuple(_tree(draft, names, below, connectives) for below in depths))


_COMMON_CONNECTIVES = (
    _Connective.OR,
    _Connective.OR,
    _Connective.AND,
    _Connective.NOT,
    _Connective.IMPLIES,
    _Connective.IFF,
)


def _boolean(draft: _Draft) -> None:
    """Fill a draft of `Family.BOOLEAN`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    draft.plant(1, 4)
    names = draft.names(choices.integer(2, 4), floors=(0, 1, 1, 2))
    for _ in range(choices.integer(1, 3)):
        draft.add(_tree(draft, names, choices.integer(1, 3), _COMMON_CONNECTIVES))
    draft.extras(names, 2)
    draft.maybe_cap(names)


def _rare_connectives(draft: _Draft) -> None:
    """Fill a draft of `Family.RARE_CONNECTIVES`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    draft.plant(1, 4)
    names = draft.names(choices.integer(2, 3), floors=(0, 1, 1, 2))
    rare = (_Connective.XOR, _Connective.ITE, *_COMMON_CONNECTIVES)
    for _ in range(choices.integer(1, 3)):
        top = choices.pick(rare[:2])
        count = 2 if top is _Connective.XOR else 3
        draft.add(_Compound(top, tuple(_tree(draft, names, choices.integer(0, 1), rare) for _ in range(count))))
    # The classifier does not look inside these connectives, so a product literal stands outside.
    draft.add(_Comparison(_Monomial.of(names[:2]), choices.pick((_Relation.LE, _Relation.NE)),
                          _Monomial(choices.integer(1, 60))))
    draft.extras(names, 1)
    draft.maybe_cap(names)


def _smooth(choices: _Choices, bits: int) -> int:
    """Draw a large product of a few easy primes.

    Args:
        choices: Source of the choices.
        bits: Size the product stops at.

    Returns:
        An integer of at least `bits` bits and at most forty more.
    """
    value = 1
    primes = choices.sample(_FACTORABLE_PRIMES, 3)
    while value.bit_length() < bits:
        prime = choices.pick(primes)
        value *= prime ** max(1, choices.integer(1, 20) // prime.bit_length())
    return value


def _large_constants(draft: _Draft) -> None:
    """Fill a draft of `Family.LARGE_CONSTANTS`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    draft.plant(2, 3)
    names = draft.names(choices.integer(2, 3), floors=(0, 1))
    bits = choices.pick((16, 30, 48, 200))
    values = {name: _smooth(choices, bits) for name in names}
    if draft.planted is not None:
        draft.planted.update(values)
    for _ in range(choices.integer(2, 4)):
        shape = choices.integer(0, 6)
        term = draft.term(names, 1, 2)
        near = term.value(values)
        if shape == 0:
            draft.add(_Comparison(term, _Relation.EQ, _Monomial(near)))
        elif shape == 1:
            draft.add(_Comparison(term, choices.pick(_ORDERINGS), _Monomial(near * choices.integer(1, 3))))
        elif shape == 2:
            draft.add(_Comparison(term, choices.pick(_ORDERINGS), _Monomial(_smooth(choices, bits))))
        elif shape == 3:
            modulus = math.gcd(near, _smooth(choices, bits)) * choices.pick((1, 1, 2, 3, 7))
            draft.add(_Divisibility(modulus, term, choices.chance(1, 2)))
        elif shape == 4:
            draft.add(_Comparison(term, _Relation.NE, _Monomial(near)))
        elif shape == 5:
            # Neighbouring constants, whose logarithms agree in floating point. They are only used
            # while they are small enough to factor, since a neighbour of a smooth number is not smooth.
            term = draft.term(names, 1, 1)
            near = term.value(values)
            gap = choices.integer(0, 2) - 1 if near.bit_length() <= 62 else 0
            draft.facts.append(_Comparison(term, _Relation.GE, _Monomial(near)))
            draft.add(_Comparison(term, _Relation.LE, _Monomial(near + gap)))
        else:
            other = draft.term(names, 1, 2, (1, _smooth(choices, bits // 2)))
            draft.add(_Comparison(term, choices.pick((_Relation.EQ, *_ORDERINGS)), other))


def _planted_large(draft: _Draft) -> None:
    """Fill a draft of `Family.PLANTED_LARGE`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    shape = choices.integer(0, 3)
    if shape == 0:
        # Fibonacci chain `x0 == x1*x2, x1 == x2*x3, ...`: the exponents grow like its numbers.
        length = choices.integer(4, 24)
        chain = [f"x{index}" for index in range(length)]
        base = choices.pick((2, 3, 6))
        values = [base, choices.pick((1, base))]
        while len(values) < length:
            values.append(values[-1] * values[-2])
        draft.planted = dict(zip(reversed(chain), values, strict=True))
        draft.floors = dict.fromkeys(chain, 1)
        if values[1] == base and choices.chance(1, 2):
            draft.floors[chain[-2]] = 2
        else:
            draft.add(_Comparison(_Monomial.of([chain[-1]]), _Relation.NE, _Monomial(1)))
        for first, second, third in zip(chain, chain[1:], chain[2:], strict=False):
            draft.add(_Comparison(_Monomial.of([first]), _Relation.EQ, _Monomial.of([second, third])))
    elif shape == 1:
        # Repeated squares `x1 == x0*x0, x2 == x1*x1, ...` from `x0 >= 2`.
        length = choices.integer(3, 13)
        chain = [f"x{index}" for index in range(length)]
        root = choices.integer(2, 6)
        draft.planted = {name: root ** (1 << index) for index, name in enumerate(chain)}
        draft.floors = {**dict.fromkeys(chain, 0), chain[0]: 2}
        for low, high in zip(chain, chain[1:], strict=False):
            draft.add(_Comparison(_Monomial.of([low, low]), _Relation.EQ, _Monomial.of([high])))
        draft.add(_Divisibility(choices.pick((2, 3, 5)), _Monomial.of([chain[-1]]), True))
    elif shape == 2:
        # x/y is close above the square root of a non-square, so both have to be large.
        radicand = choices.pick((2, 3, 5, 6, 7))
        bottom = choices.integer(20, 20_000)
        top = math.isqrt(radicand * bottom * bottom) + 1
        excess = top * top - radicand * bottom * bottom
        scale = max(1, (bottom * bottom - 1) // excess)
        draft.planted = {"x": top, "y": bottom}
        draft.floors = {"x": 1, "y": 1}
        squares = _Monomial.of(["x", "x"]).powers, _Monomial.of(["y", "y"]).powers
        draft.add(_Comparison(_Monomial(1, squares[0]), _Relation.GT, _Monomial(radicand, squares[1])))
        draft.add(
            _Comparison(_Monomial(scale, squares[0]), _Relation.LT, _Monomial(radicand * scale + 1, squares[1]))
        )
        for name in ("x", "y"):
            draft.add(_Divisibility(choices.pick((2, 3, 5)), _Monomial.of([name]), choices.chance(1, 2)))
    else:
        # Large lower bounds, with equalities and orderings that hold at the planted values.
        draft.planted = {}
        names = draft.names(choices.integer(2, 4), floors=(0,))
        for name in names:
            value = _smooth(choices, choices.integer(24, 90))
            draft.planted[name] = value
            draft.floors[name] = 1 << (value.bit_length() - 1)
        for _ in range(choices.integer(2, 4)):
            draft.add(draft.literal(names))


def _known_unsat(draft: _Draft) -> None:
    """Fill a draft of `Family.KNOWN_UNSAT`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    draft.expected = Verdict.UNSAT
    shape = choices.integer(0, 6)
    names = draft.names(4, floors=(1, 1, 2))
    first, second, third, fourth = names
    common = draft.term(names, 0, 1).powers

    def product(factors: Sequence[str], coeff: int = 1) -> _Monomial:
        """Multiply factors by the common cofactor, which is positive and so changes nothing.

        Args:
            factors: Names to multiply.
            coeff: Coefficient.

        Returns:
            The product.
        """
        return _Monomial.of([*factors, *(name for name, _ in common)], coeff)

    if shape == 0:
        # x**k == c * y**k needs `k` to divide every exponent of `c`.
        power = choices.integer(2, 3)
        prime = choices.pick((2, 3, 5, 7, 997))
        coeff = prime ** (power * choices.integer(0, 5) + 1) * choices.integer(1, 3) ** power
        draft.facts.append(_Comparison(product([first] * power), _Relation.EQ, product([second] * power, coeff)))
    elif shape == 1:
        # a <= c and b < d give a*b < c*d.
        relation = choices.pick((_Relation.EQ, _Relation.GE, _Relation.GT))
        draft.facts += [
            _Comparison(product([first, second]), relation, product([third, fourth])),
            _Comparison(_Monomial.of([first]), _Relation.LE, _Monomial.of([third])),
            _Comparison(_Monomial.of([second]), _Relation.LT, _Monomial.of([fourth])),
        ]
    elif shape == 2:
        # d | a and e | b give d*e | a*b == c*d.
        one, two = choices.integer(2, 12), choices.integer(2, 12)
        draft.facts += [
            _reshape(names),
            _Divisibility(one, _Monomial.of([first]), True),
            _Divisibility(two, _Monomial.of([second]), True),
            _Divisibility(one * two, _Monomial.of([third, fourth]), False),
        ]
    elif shape == 3:
        # The exponents of one prime do not add up in a*b == c*d.
        prime = choices.pick(_SMALL_PRIMES)
        one, two, less = choices.integer(1, 5), choices.integer(1, 5), choices.integer(0, 5)
        less = min(less, one + two - 1)
        draft.facts += [
            _reshape(names),
            _Divisibility(prime**one, _Monomial.of([first]), True),
            _Divisibility(prime**two, _Monomial.of([second]), True),
            _Divisibility(prime ** (less + 1), _Monomial.of([third]), False),
            _Divisibility(prime ** (one + two - less), _Monomial.of([fourth]), False),
        ]
    elif shape == 4:
        # No power lies strictly between two neighbouring powers.
        power, root = choices.integer(2, 3), choices.integer(1, 300)
        draft.facts += [
            _Comparison(_Monomial.of([first] * power), _Relation.GT, _Monomial(root**power)),
            _Comparison(_Monomial.of([first] * power), _Relation.LT, _Monomial((root + 1) ** power)),
        ]
    elif shape == 5:
        # Every value of a window has an excluded divisor.
        low = choices.integer(2, 400)
        high = low + choices.integer(0, 3)
        draft.facts += [
            _reshape(names),
            _Comparison(_Monomial.of([first]), _Relation.GE, _Monomial(low)),
            _Comparison(_Monomial.of([first]), _Relation.LE, _Monomial(high)),
        ]
        for value in range(low, high + 1):
            divisors = [divisor for divisor in range(2, value + 1) if value % divisor == 0]
            draft.facts.append(_Divisibility(choices.pick(divisors), _Monomial.of([first]), False))
    else:
        # a*b == p**k makes `a` a power of `p`, and every one of them is excluded.
        prime, top = choices.pick(_SMALL_PRIMES), choices.integer(1, 5)
        draft.facts.append(_Comparison(_Monomial.of([first, second]), _Relation.EQ, _Monomial(prime**top)))
        draft.facts += [
            _Comparison(_Monomial.of([first]), _Relation.NE, _Monomial(prime**exponent)) for exponent in range(top + 1)
        ]
    draft.extras(names, 1)


def _mixed(draft: _Draft) -> None:
    """Fill a draft of `Family.MIXED`.

    Args:
        draft: The draft.
    """
    choices = draft.choices
    draft.plant(1, 3)
    names = draft.names(choices.integer(2, 4), floors=(0, 1, 1, 2, 3))
    pool = list(names)
    if choices.chance(1, 3):
        pool.append(draft.define(draft.term(names, 2, 2)))
    for _ in range(choices.integer(2, 5)):
        draft.add(draft.literal(pool))
    if choices.chance(1, 3):
        draft.add(_tree(draft, pool, 1, _COMMON_CONNECTIVES))
    draft.maybe_cap(names)


_FILLERS: Mapping[Family, Callable[[_Draft], None]] = {
    Family.EQUALITIES: _equalities,
    Family.TIGHT_PAIRS: _tight_pairs,
    Family.PRIME_UPPER_BOUNDS: _prime_upper_bounds,
    Family.RATIO_WINDOWS: _ratio_windows,
    Family.SEVERAL_PRIMES: _several_primes,
    Family.ZERO_VALUES: _zero_values,
    Family.CONSTANT_DISEQUALITIES: _constant_disequalities,
    Family.STRICT_OFFSETS: _strict_offsets,
    Family.SPLIT_PRODUCTS: _split_products,
    Family.BOOLEAN: _boolean,
    Family.RARE_CONNECTIVES: _rare_connectives,
    Family.LARGE_CONSTANTS: _large_constants,
    Family.PLANTED_LARGE: _planted_large,
    Family.KNOWN_UNSAT: _known_unsat,
    Family.MIXED: _mixed,
}


def _build(family: Family, choices: _Choices, seed: int | None, context: Any) -> MdoQuery:
    """Build one query from a source of choices.

    Args:
        family: Family of the query.
        choices: Source of the choices.
        seed: Seed to record, or `None`.
        context: Z3 context of the assertions, or `None` for the main one.

    Returns:
        The query.
    """
    draft = _Draft(choices)
    _FILLERS[family](draft)
    return draft.finish(family, seed, context)


def generate(family: Family, seed: int, context: Any = None) -> MdoQuery:
    """Generate the query of a family with a given seed.

    Args:
        family: The family.
        seed: Any integer; the same seed gives the same query in every process.
        context: Z3 context of the assertions, or `None` for the main one.

    Returns:
        The query.
    """
    return _build(family, _SeededChoices(f"{family}:{seed}"), seed, context)


@st.composite
def queries(draw: st.DrawFn, family: Family | None = None, context: Any = None) -> MdoQuery:
    """Hypothesis strategy of queries, for example `@given(queries(Family.BOOLEAN))`.

    Args:
        draw: Draw function Hypothesis passes in.
        family: The family, or `None` for any of them.
        context: Z3 context of the assertions, or `None` for the main one.

    Returns:
        A query that Hypothesis can shrink and replay.
    """
    chosen = draw(st.sampled_from(Family)) if family is None else family
    return _build(chosen, _DrawnChoices(draw), None, context)


def known_verdict(query: MdoQuery, timeout_ms: int = 1000) -> Verdict:
    """Give the answer of a query from the cheapest source that has it.

    The sources are the construction of the query, an exhaustive search of its box, a search of a
    small box for a solution, and stock Z3.

    Args:
        query: The query.
        timeout_ms: Time limit for Z3 in milliseconds.

    Returns:
        A verdict that is right, or `UNKNOWN`.

    Raises:
        AssertionError: If the planted solution does not satisfy the query.
    """
    if query.planted is not None and not evaluate(query.assertions, query.planted):
        raise AssertionError(f"the planted point is not a solution of {query!r}")
    if query.expected is not None:
        return query.expected
    if query.box is not None:
        return Verdict.UNSAT if brute_force(query.assertions, query.box) is None else Verdict.SAT
    free = sum(1 for name in query.names if not name.startswith("p:"))
    small = {1: 300, 2: 60, 3: 24, 4: 12}.get(free, 5)
    if brute_force(query.assertions, small) is not None:
        return Verdict.SAT
    return z3_verdict(query.assertions, timeout_ms)
