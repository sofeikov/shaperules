# Preconditions of a chain: design

This page records the design and implementation of `sr.requires` and `shaperules.chains` ([issue #174]): the condition on a chain's names under which none of its calls raises. How to use `sr.requires` is in the guide, under [Preconditions of a chain](../guide/requires.md).

[issue #174]: https://github.com/sofeikov/shaperules/issues/174

This page explains how the guard of a chain of calls is found, why each choice was made, and how it is checked. It is for a reader changing `requires` or one of the pieces it uses. Where section 6 reports timing and path-count tables, those measurements are from the original forward-pass prototype.

```python
>>> import shaperules as sr

```

## What it answers

The rules answer one call at a time. A function is a chain of calls, and its author asks the other question: what must hold of `a`, `b` and `c` for none of these ten calls to raise? The answer is a guard, printed as Python, that a function can check at its top.

```python
>>> from shaperules.chains import Chain, Ref, Step

>>> chain = Chain(
...     inputs={"x": ("n", "d"), "w": ("e", "h"), "bias": ("g",)},
...     steps=(
...         Step("matmul", Ref("x"), Ref("w")),
...         Step("broadcast", Ref(0), Ref("bias")),
...         Step("reduce_shape", "max", Ref(1), axis=-1),
...     ),
... )
>>> pre = sr.requires(chain)
>>> print(pre.guard)
(d == e and h >= 2 and (g == 1 or g == h)) or (d == e and g >= 1 and h == 1)
>>> pre.complete
True

```

The guard is the weakest condition on the names under which no call of the chain raises: exact, "if and only if", where `complete` is True. `h == 1` is a path of its own: there the bias's `g` stretches, and `max` needs `g >= 1`.

## The forward argument holds in the code

The issue's argument is that the search goes forward. Every shape in the chain is a formula over the input names, so the cases of each call are already conditions on the inputs. That holds as the code is. `index` writes its cases over `n`:

```python
>>> def show(answer):
...     for case in answer.cases.expanded():
...         then = sr.fmt_shape(case.then.value) if isinstance(case.then, sr.Known) else case.then.refusal.kind
...         print(case.when, "->", then)
>>> show(sr.index(("n", "m"), slice(1, None)))
n >= 1 -> (n-1, m)
n == 0 -> (0, m)

```

The next call takes the first case's shape, `(n-1, m)`, and its cases come out over the same `n`, not over a name for the size before it:

```python
>>> show(sr.broadcast(("n-1", "m"), ("k", 1)))
n != 2 and (k == 1 or k == n-1) -> (n-1, m)
n == 2 -> (k, m)
n != 2 and k != 1 and k != n-1 -> broadcast

```

`compare` solves `n-1 == 1` for `n`, and `_tidy` puts a name the condition pins into the answer, so the case `n == 2` gives `(k, m)`, where `n - 1` is 1 and stretches. Three things follow for the pass, each seen in the prototype:

- **A path carries its own shapes.** On the path `n == 0` the first call gives `(0, m)`, and the second call is asked about `(0, m)`, not `(n-1, m)`. The likely reading is never used: only the shape of a case.
- **A pin is carried by substitution.** When a path's condition pins a name, `n == 2`, every shape the path holds has 2 put in for `n`, and so has the path's condition, which `compare` then simplifies. `all_of` does not do it alone: the "and" of `n == 2` and `k == n-1` stays `n == 2 and k == n-1`, where with the pin put in it is `n == 2 and k == 1`, and the "and" of `b == 1` and `b == 2*c` is `False` only once 1 is put in for `b`. The substitution must allow a formula below 0, as `n//2 - 1` is at `n` 0: `dims.substitute` raises for a negative size, which the prototype met on its first run of merged paths, so it substitutes in the formulas, as `forms.substitute` does.
- **A name the rule makes is not an input.** `Mask(shape)` with no length gives a fresh count, `k#1`, which a guard cannot name. A path whose condition holds a fresh name is open (below), unless the caller names the length, `Mask(shape, length="k")`, which makes `k` an input.

## 1. The chain as data

**Answer taken: as data, a list of steps over named inputs, as the issue proposed. A tracer over a Python function is a client's, numty's ([numty#551](https://github.com/sofeikov/numty/issues/551)).**

Only `requires` is at the top level, `sr.requires`. The types below live in the module `shaperules.chains`, which defines `requires` too, and are imported from there. The module is not named `shaperules.requires`: `__init__` imports the function under that name, which makes the package's attribute `requires` the function, not the module, so `import shaperules.requires as m` would give the function. That is how `shaperules.repairs` stands today (`import shaperules.repairs as m` gives the function `repairs`); `from shaperules.repairs import Repair` works, but the two meanings of one name are worth not repeating.

```python
@dataclass(frozen=True)
class Ref:
    """An operand: an input by name, or an earlier step by its index."""
    to: str | int

@dataclass(frozen=True)
class Step:
    """One call: a rule's name and its arguments, with a Ref wherever a shape goes."""
    rule: str
    args: tuple[Any, ...]
    kwargs: Mapping[str, Any]
    def __init__(self, rule: str, *args: Any, **kwargs: Any) -> None: ...

@dataclass(frozen=True)
class Chain:
    inputs: Mapping[str, ShapeLike]   # each input's shape, its sizes names or formulas
    steps: tuple[Step, ...]
    layouts: Mapping[str, Layout]     # optional input layouts for no_copy=True
```

A `Ref` may stand anywhere a shape does, inside a list too, so the rules keep their own signatures: `Step("concatenate", [Ref("a"), Ref(0)], axis=1)`, `Step("index", Ref(2), (0, slice(1, None)))`, `Step("reduce_shape", "max", Ref(1), axis=-1)`. A shape written out, `(3, 1)`, is a constant operand. `rule` is a name, as `repairs` takes it, so that a chain pickles, prints and compares, and so that a `Dialect` can look the rule up in its own table (below). A step's other arguments are the values a call has when the chain is written; an argument known only at run time is out (below).

The result:

```python
@dataclass(frozen=True)
class Path:
    when: Condition                 # the cases this path took, pins put in
    shape: Sizes                    # the last step's shape on this path

@dataclass(frozen=True)
class Open:
    step: int                       # the step that left the path open
    when: Condition                 # the path's condition when it stopped
    reason: str                     # the step's Unknown.reason

@dataclass(frozen=True)
class Precondition:
    guard: Condition                # the "or" of the paths that reach the end: where it holds, the chain runs
    necessary: Condition            # guard "or" each open path's condition: where it fails, the chain raises
    paths: tuple[Path, ...]
    open: tuple[Open, ...]
    complete: bool                  # no path is open
    def parts(self) -> GuardParts   # for a client that unifies names: see "A second client"
```

`guard` is the "or" of the paths that reach the end. Where `complete` is False it is still a proof in one direction: wherever it holds, the chain runs, since each path in it has been followed to the end. It is not the weakest such condition: an open path may run too. `necessary` is `guard` "or" the condition of each open path: it fails only where the chain certainly raises, since every path that could run is in it. Where `complete` is True the two are equal. A client that raises when the guard fails, as numty's codemod does ([numty#551](https://github.com/sofeikov/numty/issues/551)), raises on `necessary`, so that it never rejects a call that would run; a client that wants a proof uses `guard`. `open` lists, for each path stopped, the step and the reason, which is what the issue asks the result to say ("which call left it open").

`sr.requires(chain, facts=..., expect=..., max_paths=256, *, no_copy=False)` takes the caller's facts, a shape the last step must have, the most paths the pass follows (section 6), and whether every `reshape` and `ravel` must keep the buffer.

`expect=` adds to each path, at the end, that the last shape equals the shape expected: a path of another rank is dropped, and one of the same rank gets `compare(a, "==", b)` for each axis. It needs nothing new.

**Dialects.** A `Dialect` holds every rule as an attribute and `repairs` as a plain one (`PLAIN` in `_dialect.py`). `requires` sits beside `repairs` as a rule of `PLAIN`, but it asks each step through the dialect's own attributes, not the module's functions: they carry the rules the library holds, its bug guards and its limits, which `repairs` does not need, since it asks four rules that every library holds. So `Dialect.requires` is the module's `requires` given the dialect's table of rules, and a rule the library does not hold answers `Unknown` with no cases, which opens the path at that step, as any rule without cases does. The refusals of the cases need nothing: `_raises.relabel` already relabels them, and they are dropped anyway. A rule holds only a `Known` answer to the limits, and the functions of `shaperules.layout` know none, so the pass holds the shape of each case and of each view to them itself ([#306](https://github.com/sofeikov/shaperules/issues/306)).

## 2. The forward pass

From one path, `TRUE`, with the inputs' shapes:

1. For each step, for each path, ask the rule about the path's shapes, with the facts of the path (question 3).
2. `Known`: the path goes on with that shape. `Refused`: the path is dropped.
3. `Unknown` with cases: one new path per case of `cases.expanded()` with a shape. Refusals are dropped there and then. The new path's condition is the "and" of the old one and the case's; a pin it holds is put into the condition and into every shape. A path whose condition is `FALSE`, or whose facts contradict each other (`Contradiction`), is dropped.
4. `Unknown` without cases: the path is open at this step.
5. Paths whose shapes still to be read are all equal are one path, their conditions joined by "or" (section 6).
6. The guard is the "or" of the paths left after the last step.

Splitting along `expanded()` and not along each `Split` is what keeps the count down: a place whose cases give one shape, and refusals, does not multiply. A broadcast with five axes of `n` against 3 has five places, each "3, or the refusal", and is one path. `_tidy` has already joined cases with one answer by "or". What does multiply is a place with two shapes: `squeeze` of a size that may be 1, a slice whose length depends on the axis, `broadcast` of two names (`n == 1` gives `m`, otherwise `n`).

Exactness. The cases of one call cover every assignment, one case each (`Cases` documents it, and the oracle checks it for every rule that writes them). So the paths after each step cover every assignment at which no earlier call raised, each exactly once, and the guard is exact once every path has been followed to the end. Dropping a path whose condition never holds loses nothing; keeping one that never holds, where the simplifier cannot see it, is not wrong either, since its condition never holds: it costs paths and text, not exactness. The prototype checked this against NumPy (below): no guard disagreed with NumPy at any assignment.

## 3. Facts that hold a condition

The issue's prerequisite 2 asks for facts that hold a condition, so that a path's condition narrows the calls after it.

**What `Facts` holds.** Bounds (`name >= c`, `name <= c`, `name <= size` over other names), `name != c`, divisibility (`c` divides `name`), equalities (`name == value` for an integer, another name or a formula), and a run's least rank (extended in [#176](https://github.com/sofeikov/shaperules/issues/176)). `Condition.as_facts` turns any of those, or their "and", into facts, and returns None for disjunctions, non-divisibility and general inequalities:

```python
>>> c = sr.cases
>>> print(c.compare("n", "!=", 1).as_facts(), c.compare("b", "==", "2*c").as_facts(), c.divides("a", 4).as_facts())
Facts(n != 1) Facts(b == 2*c) Facts(a % 4 == 0)
>>> print((c.compare("n", "==", 1) | c.compare("n", "==", 3)).as_facts(), (~c.divides("a", 4)).as_facts())
None None
>>> c.compare("n", ">=", 1).as_facts()
Facts(n >= 1)

```

`Cases.under(facts)` drops each case the facts rule out (`_reduce`, case by case), takes out of a condition what the facts settle, and, where the cases left are all bounds, takes the one answer they share under the facts (`_common`). A rule given facts reads them through `ACTIVE` in its own checks, and narrows its cases by them in `with_cases`.

**Answer taken: the path carries its condition beside the facts, and `Facts` is not extended for `requires`.** Each path holds its condition, a `Condition`, and the facts of its bound parts: the caller's facts, then `as_facts` of each part of the condition joined by "and" that is a bound. The rule is asked with those facts; its cases are then joined with the path's condition by `all_of`, after the pins are put in, and a case whose "and" is `FALSE` is dropped. Why:

- **It is exact whatever the facts can say.** A disjunction, `b == 1 or b == 2*c`, is carried as it is. Facts that could not say it would lose it; the path condition never does, and the guard is the "or" of those conditions.
- **The joins already drop what the facts would.** `all_of` merges the comparisons of one name, so `n != 1` from a `squeeze` and `n == 1` from a second `squeeze` of the same axis are `False`; the opposite of a part beside it is found the same way. With pins put in, `b == 2*c` and `c == 1` give `b == 2`. In 300 random chains (below), the number of paths was the same with and without the facts.
- **The facts still close calls without cases.** A rule that writes no cases but reads its facts proves more under them. After `x[0]` the path holds `n >= 1`, and `max` over that axis is proven:

```python
>>> sr.reduce_shape("max", ("n", "m"), axis=0).reason
'the reduction needs an element: n must not be 0'
>>> sr.fmt_shape(sr.reduce_shape("max", ("n", "m"), axis=0, facts=sr.Facts().at_least("n", 1)).unwrap())
'(m,)'

```

In the chain `x[0]`, then `max(x, axis=0)`, the guard is `n >= 1` and is complete both because `x[0]` records `n >= 1` in the path facts and because `max` writes its own case `n >= 1`.

`Facts` now supports `!=` (`not_equal`), divisibility (`multiple_of`), and equalities of formulas (`equal`) from [#176](https://github.com/sofeikov/shaperules/issues/176), and `Condition.as_facts` converts `n != m` as well as `n != c`, divisibility, and `name == formula`. Disjunctions, non-divisibility, and compound-formula inequalities stay in the path condition. The helpers `requires` uses on `Condition` are built in `cases.py`:

- `Condition.substitute(pins)`: the condition with integers put in for names, rebuilt with `compare` and `divides` so that it simplifies, formulas below 0 allowed;
- `Condition.facts_part(facts)`: the facts of the bound parts of an "and", the rest left out, where `as_facts` returns None for the whole when one part is not a bound;
- `_pins` made public as `Condition.pins()`.

## 4. Which rules needed cases first

When this design was written, only `broadcast`, `where`, `clip`, `broadcast_arrays`, `index` with integers and slices, `squeeze`, `reshape`, `partition` and `argpartition` wrote cases, and `concatenate` under torch for its legacy `(0,)`. Since then, every item in the table below has been implemented: the products, the joins, `broadcast_to`, the reductions that need an element (`reduce`, `arg_reduce`, `reduce_shape`), `diff`, `tile`, `repeat`, `pad`, `reshape` where a common symbolic factor leaves an integer divisor, and `index` with `IntArray`, `Mask`, lists, and zero-step checks before a refusal all write cases. Every rule without cases that answers `Unknown`, as well as irreducible symbolic `reshape` divisors, `ANY`, and runs of axes, still opens the path.

The table below records the original call counts from numty's benchmark (`bench/ml.py`, `bench/mathlib.py` and the projects under `bench/hunt`, 68 files and about 23,600 lines), method calls (`a.dot(b)`, `a.sum()`) included, that set the implementation order. A rule that is `Known` for any named sizes, as `sum`, `transpose` with no axes and `outer` are, needs no cases.

| Rule | Calls | Cases needed | Effort, from the code |
|---|---|---|---|
| `dot`, `matmul` (`@`), `inner`, `vecdot`, `tensordot` | 212 for `dot`, and `@` | The inner sizes are equal; the batch axes broadcast | Small. The core goes through `_assemble.meet`, which has the shape of `stretch` without the 1s: a `meet_split` beside `stretch_split` writes "all equal, or the refusal". The batch axes of `matmul` already go through `stretch`, so `stretch_split` serves. |
| `hstack`, `vstack`, `column_stack`, `stack`, `concatenate` | 118 | The sizes off the joined axis are equal; the joined axis is a sum | Small to medium. Each goes through `meet` per column; the joined size is a sum, no condition. The 1-d special cases of `hstack` and `column_stack` read the rank, which is known. |
| `reshape` with names in the other sizes | 84 for every `reshape`, some of them | `(b*s*d) % (4*b*s)` is `d % 4` where `b*s >= 1` | Medium. `divides` takes an integer divisor only. A quotient with the common factor taken out, `d // 4`, and the case `b*s == 0` would give the attention reshape its cases. |
| `max`, `min`, `argmax`, `argmin` and the other reductions that need an element | 56 for these four | The axis is at least 1, or the array has an element | Small: one condition, `size >= 1`, or a product `>= 1` for `axis=None`. |
| `ravel` | 24 | None for its shape | Its shape is `Known`; only `no_copy` needs its layout's cases (below). |
| `broadcast_to` | 16 | Each size is the target's or 1 | Small: `stretch_split` with the target first. |
| `tile`, `repeat`, `pad`, `diff` | 23 | Counts and widths not negative, `diff`'s `n` within the axis | Small each, rare. |
| `index` with an `IntArray` or a `Mask` | not counted | The axis has an element; the mask's size is the axis's | Medium: the positions' bounds, and the mask's size `0 or n`. |

`numpy.linalg` (89 calls of `solve`, `inv` and `cholesky`) and `einsum` (20) have no rule at all, so they open a path; that is a gap in the rules, not in `requires`.

So the order: the products, then the joins, then the reductions that need an element and `broadcast_to`, then `reshape` with names in the other sizes and the advanced index. The first three are one small change each to the rule and to the property test that already checks the cases of every rule that writes them.

## 5. No copy

`no_copy=True` adds to the guard that no `reshape` or `ravel` of the chain copies. The layouts already say which: `layout.reshape` and `layout.ravel` follow NumPy's own procedure with formulas. What they answer:

```python
>>> from shaperules import layout
>>> t = layout.transpose(layout.c_order(("n", "m"))).unwrap()
>>> layout.text(t)
'shape (m, n), strides (1, m), offset 0'
>>> layout.reshape(t, (-1,)).reason
'reshape keeps the buffer or not depending on whether m is 1'
>>> layout.ravel(t).reason
'the stride m must be 1 or the size n must be 1; the stride 1 must be n or the size m must be 1'

```

`no_copy=True` required `layout.reshape`, `layout.ravel`, `c_contiguous`, `f_contiguous`, `layout.index` and `layout.squeeze` to write lazy cases. Those rules now handle all four places above:

- **a size that may be 1**, `_without_ones`: the axes of length 1 are left out before the groups are matched. Cases: `d == 1` and `d != 1`, each answered again;
- **two products whose order is not known**, `_compare` in `_split`: `n` against `m*k`. Cases: `n == m*k`, and the two orders, where the procedure then goes one way or the other;
- **a stride that may or may not be the one C order needs**, `_split`'s check of `oldstrides[ok]` against `olddims[ok+1] * oldstrides[ok+1]`. Cases: the strides equal, a view; unequal, a copy;
- **an array that may be empty**, which NumPy reshapes into a view. Cases: a size is 0, or none is. `ravel` asks `c_contiguous`, whose reasons are already its conditions, written in words.

`layout.index` writes the same cases as `index` for slices whose length depends on the axis, so a strided view keeps a layout on each path.

The rules record a copy as a refusal of its own kind, `reshape-copies`, which `no_copy` drops as `requires` drops a refusal. The chain then carries a layout beside each shape: an input in C order unless the chain gives its layout, the result of a view (`index`, `transpose`, `swapaxes`, `moveaxis`, `expand_dims`, `squeeze`, `reshape`, `ravel`) through `layout`, and every other result a new array, except a NumPy scalar. That array is in C order where the rule always gives one (`chains._C_ORDER_RULES`, and `dot` and `inner` of operands with axes) or where the strides of every operand are known to be those of C order (`chains._c_laid`), or where at most one axis is not proven of size 1 (`chains._one_long`), since NumPy packs a new array; `diff` for `n=0` gives its operand back, and is not new (`chains._is_new`). NumPy's ufuncs and the functions built on them lay out any other result like their operands (`order="K"`); an advanced index of an operand in C order is in C order where its first item that is not `None` is not a slice and the order of the index arrays does not show (below). Elsewhere, and for `broadcast_to`, `broadcast_arrays`, `argwhere` and `nonzero` (`chains._STRIDED_RULES`), its layout is unknown (`chains._Unlaid`): a view of it keeps that, and a `reshape` or `ravel` of it is left open unless it is a `reshape` proven to join no two axes ([#230](https://github.com/sofeikov/shaperules/issues/230)). The layouts are NumPy's: `layout` is not part of a `Dialect`, JAX has no views, and torch's views were not measured, so `no_copy` with a library other than NumPy is refused with `ValueError`.

**Index arrays.** An `IntArray` has a shape and no layout ([#350](https://github.com/sofeikov/shaperules/issues/350)). NumPy makes the result of an advanced index in C order, whatever the index arrays are, where the axes the key leaves (slices, `...` and `None` too) hold a number of elements other than 1. Where they hold exactly one element, or the key leaves no axis, NumPy lays the result out like the index arrays, as it does for a ufunc (`order="K"`). For example, with `ids` of shape `(2, 3)` in F order, `np.zeros((6, 2))[ids]` is in C order, and `np.zeros((6, 1))[ids]`, `np.zeros((6, 2))[ids, 0:1]` and `np.zeros(6)[ids]` have the strides of `ids`. An array with one axis longer than 1 at most has no order to give, so `x[i[:, None], j]` is in C order; a mask gives such arrays, and so does a list. `chains._index_ordered` writes this as a condition on the sizes, for `table[ids]` `d != 1 or b == 1 or t == 1`. Where it is not proven, the result is an `_Unlaid` that carries the condition as `unless`. A step that lays out its result like its operands joins the conditions of its operands by "and". A path is split by the condition only where a view reads the array and a `reshape` or `ravel` comes then or later (`chains._by_order`), so eight lookups joined into one array split it once and not eight times. A `reshape` that joins no two axes is a view for every layout (`chains._any_order`): each axis is proven the product of new axes of its own, so `(b, t, k)` to `(b, t, 1, k)` needs no fact on whether a size is 1. Such a step, `expand_dims` and `squeeze` keep C order, so they pass `unless` on and split nothing (`chains._ORDER_KEEPING`). An adapter of such a result has the view `Unknown` unless the condition is proven.

**Arrays with no elements.** `layout.c_contiguous` is True for each of them, but it says nothing about a result laid out like one: `numpy.sum` over an axis of size 0 gives a result with elements, in the order of the operand's strides ([#301](https://github.com/sofeikov/shaperules/issues/301)). So `chains._c_laid` reads the strides alone, and never answers True because a size is 0. For example, `x` of `(3, 2, 4)` has the strides `(8, 4, 1)`; `swapaxes(x, 0, 1)[..., 0:0]` has `(4, 8, 1)`, and so its sum over the last axis is not in C order. NumPy reads a size 0 as 1 when it makes strides, so a new array of `(3, 2, 0)` is given `(2, 1, 1)`, not the `(0, 0, 1)` of `layout.c_order`: a later `swapaxes` then shows in the strides. (`numpy.zeros((3, 2, 0))` has strides of 0 alone, and a sum over it is in C order after a `swapaxes` too; `requires` leaves that open.) A layout does not say everything here, since a `reshape` of an array with no elements gives it new strides, in C order, unless the new shape is written out in full and is the one it has. `expand_dims` is a `reshape` in NumPy, and `x[None]` is not. So the result of `reshape`, `ravel` and `expand_dims` (`chains._RESHAPES`) keeps the operand's strides where the new shape is proven to be the old one, and is in C order where the strides are certainly new and the operand is in C order or proven to have no elements. For example, `x[:, 0:0]` of a `(3, 4)` array has the strides `(4, 1)`; a `reshape` to `(3, 0)` keeps them, and one to `(3, -1)` gives `(1, 1)`. Elsewhere it has the layout the rule gives, and `chains._Laid` marks it `unsure` unless the operand is proven to have elements. A slice with a step other than 1 gets the mark too where the result may have no elements, since NumPy does not multiply the stride of an axis it cuts to nothing: `x[0:0][::2]` has the strides of `x`. Every other view passes the mark on, and with it `_c_laid` is True only where every size is proven at least 1, or at most one is not 1.

A `reshape` or `ravel` of an array with no elements is always a view, so it is followed also where the layout is unknown and a size is proven 0.

**NumPy scalars.** Where a result has no axes, NumPy gives a scalar, not an array, for the products but `tensordot`, the reductions, `clip`, `searchsorted` and an index by an integer for every axis with no `...` (`chains._SCALAR_RULES`). `transpose`, `squeeze`, `moveaxis`, `swapaxes`, and `diff` with `n=0`, give a scalar back for a scalar (`chains._SCALAR_KEEPING`). `reshape` and `ravel` of one always copy (`chains._Scalar`). Three kinds of call may give a scalar or an array, so a `reshape` or `ravel` of their result is left open, and every other view is followed: `function_shape`; `broadcast`, which stands for `x + y`, a scalar, and for the shape alone; and `median` and the quantiles with `keepdims=True` (`chains._ARRAY_KEEPING`), which give an array in NumPy 2.5, also where `reduce` stands for them.

## 6. How many paths, and what they cost

The original prototype of the pass, over the rules that wrote cases then, was run on six chains written to look like real code and on 300 random ones. Two chains used stand-ins for cases that were not written yet (`matmul` and `max` now write them directly): `matmul` of two operands of rank 2 or more (the inner sizes equal, the batch axes through `broadcast`'s cases) and `max` along an axis (the axis at least 1). Each guard was checked, as Python, against NumPy at every assignment of the sizes 0 to 3. Times are one process on a laptop, the rules' own cost included.

| Chain | Calls | Names | Most paths | Time | Guard | Tidied |
|---|---|---|---|---|---|---|
| Image stencil: two crops, add, rows of 4, a column, `squeeze`, `clip` | 7 | 2 | 6 | 2.0 ms | 386 chars | 203 |
| Two sources: a mask `[..., None]`, `where`, a slice, add, flatten, `[::2]` | 6 | 6 | 8 | 4.4 ms | 588 | 500 |
| `squeeze` of three names, then add, slice, add, flatten | 5 | 4 | 24 | 10.5 ms | 1664 | 689 |
| Broadcast of names against names, four times, a slice, `clip` | 6 | 5 | 18 | 10.4 ms | 1680 | 1658 |
| MLP, stand-ins: `@`, add, `clip`, `@`, add, `max`, a slice | 7 | 8 | 8 | 5.6 ms | 672 | 290 |
| Attention, stand-ins: `[..., None]`, `squeeze`, slices, `@`, `where`, `max`, flatten, `[:4]` | 9 | 8 | 16 | 8.2 ms | 1620 | 608 |

Every guard agreed with NumPy at every assignment: 136,000 assignments in all, up to 65,536 for one chain.

The 300 random chains drew 5 to 10 calls of `broadcast`, `where`, `clip`, `index`, `squeeze` and `reshape` over two or three operands of rank 1 to 3, each size one of four names or 1, 2, 3. Every chain was complete, and no guard disagreed with NumPy at any of the 11,226 assignments checked. The largest number of paths at any step had a median of 2, a 90th percentile of 7 and a maximum of 28; the time a median of 0.7 ms, a 90th percentile of 2.9 ms and a maximum of 16 ms. The guard had a median of 52 characters and a maximum of 3,639.

The growth is where the issue said it would be, in places with two shapes:

| Chain | Paths | Time | Guard |
|---|---|---|---|
| `squeeze` of `(a, b, c, d, e, f)`, then add `(g,)` | 64 | 31 ms | 5,733 chars |
| `broadcast` of three shapes of four distinct names each | 81 | 19 ms | 13,469 chars |

Each name that may be 1 doubles the paths of a `squeeze`, and each axis of two or three distinct names multiplies the paths of a broadcast by two or three: 2^6 and 3^4 above. Those are the products the issue's 3^5 counted, and they are real: the shapes after them differ.

Many of those paths differ only in a shape no later step reads. The MLP splits on `h == 1` at the first bias, into `(n, h)` and `(n, g)`, and after the next `@` both paths hold `(n, o)`. Merging paths after each step whose shapes still to be read are equal, the shapes of the steps a later step names and the last one, joins their conditions by "or" and keeps the guard exact:

| Chain | Most paths | Merged where the shapes still read agree |
|---|---|---|
| Image stencil | 6 | 5 |
| Two sources | 8 | 8 |
| `squeeze` then add, slice, add, flatten | 24 | 16 |
| Broadcast of names against names | 18 | 7 |
| MLP, stand-ins | 8 | 2 |
| Attention, stand-ins | 16 | 8 |
| 300 random chains, 90th percentile and maximum | 7 and 28 | 5 and 24 |

Every merged guard agreed with NumPy where it was checked: the 300 random chains, and the four chains of six names or fewer. Merging every shape, not only those still read, never fired: two paths always differed in the shape of some step. A merged path's condition is an "or", so its facts are those of the parts the paths share, often none; all 300 random chains were still complete.

Where the joined condition holds more than 32 comparisons, the parts the paths share are written once ([#326](https://github.com/sofeikov/shaperules/issues/326)). For example, the bias of a layer splits the path of condition `A` in two, and the next `@` merges `A and B` with `A and C`: the condition is then `A and (B or C)`. As `(A and B) or (A and C)` it would double at each layer, and 16 layers of `x @ w + b` gave a guard of 6 million characters. Their guard now has 2,822. A shorter condition stays an "or" of one clause for each path: it reads well, and the rewrites of section 7 compare clauses that stand beside each other, so they do more there.

This does not bound every chain. In `(x @ w + b) + x`, each path after a layer comes from every path before it, and those share little, so the conditions grow by a factor of 3 a layer. So the pass also counts the comparisons of all its paths after each step, and stops where there are more than 256 for each of `max_paths`, or of 256 where `max_paths` is less. The paths are then open at that step with the reason "too many comparisons". That is about a megabyte of text, and a few seconds.

**Answer taken: split along `expanded()`, drop refusals and `FALSE` at once, merge paths whose shapes still to be read agree, and cap the paths.** Over the cap, `max_paths`, 256 unless the caller gives another, the pass stops and the paths it holds are open at that step, with the reason "too many cases"; `complete` is False, and `necessary` holds wherever those paths do. The cases of one layout stop after 256 steps, and one walk shares a 3,072-unit budget across all its views counting search steps, expanded cases and Z3 questions (see [Layouts](layouts.md)); a path that meets either limit is open with the reason "too many layout cases". The caps on the paths and on their comparisons keep a client such as numty, which runs inside mypy, from a guard of megabytes. A `Path` then holds the last shape, not every step's, since a merged path has one shape only where it is still read.

## 7. Exact and minimal

The guard is exact where `complete` is True: the prototype's agreed with NumPy everywhere. It is not small. It is the "or" of the paths, each an "and" of the cases it took, and the image stencil prints, for `(h-1)*(w-1)` elements in rows of 4,

```text
(w == 1 and h == 0) or ((w == 1 or w == -h-w+(h*w+3*h+3*w+1)//4) and h >= 1 and (h*w-h-w+1) % 4 == 0 and w >= 1) or ...
```

where `(h*w-h-w+1)//4 + ...` is `(h-1)*(w-1)//4` written out, since `PolyForm` keeps a sum of monomials and does not factor.

**Answer taken: exact, and the simplifier's best, not a minimum, as the issue proposed.** A minimum over products and floored divisions is not computable in general. Two cheap rewrites of the "or" of the paths, applied until nothing changes, take out most of what the splitting adds:

- `(A and X) or (A and not X and B)` is `(A and X) or (A and B)`: a path that took the other side of a split drops it;
- `A or (A and B)` is `A`.

They took the guards above from 386 to 203 characters, 1,664 to 689, 672 to 290 and 1,620 to 608, in 0.1 to 1.1 ms, and 5,733 to 3,374 in 26 ms for 64 paths; each tidied guard agreed with the guard it came from at every assignment of the sizes 0 to 3. Where the paths differ in their own conditions, as the broadcasts of names do, they help little: 1,680 to 1,658. They go in `requires`, after the pass; better spellings are the simplifier's, not this design's.

## 8. A second client: annotations

[numty#27](https://github.com/sofeikov/numty/issues/27) asks for annotations written for unannotated NumPy code: `F64[...]` signatures from the calls a function makes. `requires` gives what a signature names. Each axis of an unannotated parameter gets a fresh name, `x: (x0, x1)`, `w: (w0, w1)`, and the guard says which of them must be one size: `x1 == w0`. An equality that solves for one name, `b == 2*c`, says the size `b` is written `2*c`.

So the result exposes its parts, not only their text. `Precondition.parts()` and `Path.parts()` give:

```python
@dataclass(frozen=True)
class GuardParts:
    same: tuple[frozenset[str], ...]    # names that must be one size: x1 == w0 == k
    solved: Mapping[str, Dim]           # a name written as a formula of others: b -> 2*c
    bounds: Facts                       # n >= 1, k <= n
    divides: tuple[Divides, ...]        # 4 divides a
    other: Condition                    # "or", "!=", comparisons of formulas: what a signature cannot say
```

`Precondition.parts()` reads the parts every path holds, the "and" common to the whole guard; `Path.parts()` reads one path's. `same` and `solved` are what a signature uses; the rest is what an annotation cannot say, and a client reports it, or emits a run-time guard for it. The names come from the condition's comparisons: `Compare(a, "==", b)` of two names joins their classes, as `Facts.equal` already fixes two names to one another, and `solved` uses the solving `compare` already does for one name of coefficient 1.

The limits, which the client meets and `requires` does not hide:

- **Rank.** An unannotated parameter's rank is not known. A run of axes, `(*X,)`, writes no cases today, so the path is open at once. The other way is one `requires` per choice of ranks, 1 to 3 for each parameter, and to keep the ranks under which the guard is not `FALSE`. Three parameters are 27 chains, at the times above about a tenth of a second.
- **"Or".** `n == 1 or n == 3` gives no single annotation, and `g == 1 or g == h`, a bias added to rows, gives two. A client wants the reading where no name is 0 or 1, the reading `Unknown.likely` takes: under it `g == 1` is dropped and `g == h` is left. `Path.parts(generic=True)` drops each part of an "or" that pins a name to 0 or 1, and the path whose condition holds with every name large is the one a signature describes. That is a reading, not a proof, as `likely` is.
- **Paths.** Different paths give different signatures. Only the parts common to every path are the function's; the rest belongs to one path.

## 9. Libraries

`sr.library("jax").requires(...)` and torch's take each step through the dialect's rules (question 1), so the guard is that library's. They differ from NumPy's wherever the cases do: JAX clamps an integer index out of range, so `x[5]` adds only `n >= 1` to JAX's guard, where it adds `n >= 6` to NumPy's; torch's `squeeze` with an axis ignores a size other than 1 where NumPy raises. Nothing in the pass depends on the library.

## 10. What is out

- **Branches and loops over values.** The chain is straight-line. A client that reads an `if` gives the calls under it the branch's test as facts, as numty's `_guards.py` does, and asks for each branch.
- **Arguments known only at run time.** A step's arguments other than shapes are values in the chain: `axis=-1`, a slice, `kth`. A slice bound that is itself a size of the chain, `x[:n]`, is a formula and is in; an index read from data is out.
- **Sizes made by values.** The count of a mask, `nonzero`, a fresh name from `Mask(shape)`: the path is open (above).
- **Runs of axes.** A run writes no cases, so a chain over `(*B, n)` is open at its first call that would split. The cases of the sizes around a run ([Cases: design](cases.md), Next) come first.
- **Element types.** `requires` is about shapes. A call refused for its element types is a `Refused` that holds at every size, so it empties the guard, as it should, but the chain does not carry types; a client gives each step's types as arguments where the rule takes them.

## 11. How it is checked

As the cases are, one level up. A property test in `tests/test_requires.py` draws chains of two to five calls of the rules that write cases, over two to four names and a few integers, and for every assignment of the sizes 0 to 3:

- the guard, printed as Python and evaluated, gives `guard.holds`;
- where `complete` is True, the guard holds exactly where the chain runs in NumPy without raising, on arrays of zeros of those shapes;
- where `complete` is False, the guard holds only where the chain runs: it stays a proof in that direction;
- `necessary` holds wherever the chain runs, and equals the guard where `complete` is True;
- on the path that holds, the last shape is the shape NumPy gives;
- with `expect=`, the guard holds exactly where the chain runs and the last shape is the one expected; with `no_copy=True`, also where `np.shares_memory` says each `reshape` and `ravel` kept the buffer, or the array has no element.

The prototype's checks are this test without Hypothesis: 300 chains, 11,226 assignments. Four names at sizes 0 to 3 are 256 assignments, and five calls at each about 10 µs of NumPy: 200 examples cost about 2.5 s in one process, under a second over the `test` job's workers, plus the rules' own time, a few ms an example. It runs in the existing `test` job of `ci.yml`, NumPy only, on every pull request; it adds no job and no JAX or torch call.

The JAX and torch guards are checked later, and their cost given before. The cheap path for JAX is to trace the whole chain once per assignment with `jax.eval_shape`, which `answer` of `_Jax` in `tools/libraries.py` already uses: about 51,000 traces for 200 chains, too many for a pull request at a few ms each. It goes into `libraries-weekly.yml`, or into the `JAX (property tests)` jobs with fewer examples, decided with the numbers from CI in that pull request.

## Decisions

The maintainer answered the four questions this page left open.

1. **The guard where the chain is not complete.** `guard` stays the sufficient condition, the "or" of the closed paths, and `necessary` is beside it, `guard` "or" each open path's condition. A client that raises on a guard raises on `necessary`; one that wants a proof uses `guard` (section 1).
2. **The cap.** 256 paths by default, and `max_paths=` on `requires` for the caller to change it (section 6).
3. **Names.** Only `requires` at the top level. `Chain`, `Step`, `Ref`, `Precondition`, `Path`, `Open` and `GuardParts` live in `shaperules.chains` (section 1).
4. **Facts that are not bounds.** `!=`, divisibility and a name equal to a formula were built separately in [#176](https://github.com/sofeikov/shaperules/issues/176) (section 3).

## Sub-issues

All eight sub-issues below are built in `main`:

1. **Cases for the products.** `matmul`, `dot`, `inner`, `vecdot` and `tensordot` write cases: the inner and summed sizes are equal, through a `meet_split` beside `stretch_split`, and the batch axes of `matmul` and `vecdot` through `stretch_split`. The property tests that check every rule's cases check these. Cases: design's list of rules that write cases, and its Next, are updated.
2. **Cases for the joins and `broadcast_to`.** `concatenate`, `stack`, `hstack`, `vstack`, `column_stack` and `dstack`: the sizes off the joined axis are equal, column by column, through `meet_split`; `broadcast_to`: each size is the target's or 1. Held as the cases of every rule are.
3. **Cases for the reductions that need an element.** Every reduction whose `Reduction.empty` is not `Empty.FINE` writes `size >= 1`, or the array's number of elements `>= 1` for `axis=None`, and the case where it raises. Then the other small ones: `diff`'s `n` within the axis, negative counts of `tile` and `repeat`, negative widths of `pad`.
4. **Path conditions.** `Condition.substitute(pins)`, which puts integers in for names and simplifies, a formula below 0 allowed; `Condition.pins()`, public; `Condition.facts_part(facts)`, the facts of the bound parts of an "and". Property tests: each agrees with `holds` at every small assignment.
5. **`sr.requires` over data.** `shaperules.chains` with `Chain`, `Step`, `Ref`, `Precondition`, `Path`, `Open`; the forward pass of this page with `max_paths`, `guard` and `necessary`, and the two rewrites of the guard; `expect=`; `Dialect.requires` through the dialect's own rules. `tests/test_requires.py` holds the guard to NumPy as above. A guide page, with the MLP above as its example, and the API reference.
6. **The guard's parts.** `GuardParts`, `Precondition.parts()` and `Path.parts(generic=...)`, for numty#27: names that must be one size, names solved as formulas, bounds, divisibility, and the rest. Tested by rebuilding the condition from its parts and holding it to the original at every small assignment.
7. **Cases for a copy, and `no_copy=True`.** `layout.reshape`, `layout.ravel`, `c_contiguous` and `layout.index` write cases, a copy as the refusal `reshape-copies`, at the four places listed above; `requires` carries a layout beside each shape and drops a path that copies. Held to `np.shares_memory` on NumPy.
8. **`reshape` with names in the other sizes, and the advanced index.** `(b*s*d)` into `(b, s, 4, -1)` writes the cases `b*s >= 1 and d % 4 == 0`, `b*s == 0`, and the refusal, by taking the common factor out of the quotient; `index` with an `IntArray` writes "the axis has an element", and with a `Mask` "the mask's size is the axis's".

#174 is built: `sr.requires` and `shaperules.chains` are public, documented in [Preconditions of a chain](../guide/requires.md), and tested against NumPy in `tests/test_requires.py`.
