# Repairs

A `Refused` or an `Unknown` says what does not fit, and on which axis. It does not say what would fit. The commonest shape mistakes are fixed by one small edit, such as an axis that was not added or two axes the wrong way round. `repairs` finds those edits. It edits the operands of a call in small ways, asks the rule again, and keeps each edit after which the answer is `Known`.

```python
>>> import shaperules as sr

```

## Asking

A vector and a matrix that do not broadcast:

```python
>>> sr.broadcast(("n",), ("n", "k")).reason
'sizes at axis -1 must be equal or 1: n and k'

>>> def show(found):
...     for repair in found:
...         print(f"{sr.fmt_shape(repair.result):12} {repair}")

>>> show(sr.repairs(sr.broadcast, [("n",), ("n", "k")]))
(n, k)       operand 0: add an axis of size 1 at -1
(n, k, n)    operand 1: add an axis of size 1 at -1
(k, n)       operand 1: swap axes -2 and -1
(n, n, k)    operand 0: add an axis of size 1 at -1; operand 1: add an axis of size 1 at -2
(1, n, k)    operand 0: add an axis of size 1 at -1; operand 1: add an axis of size 1 at -3

```

The rule is `broadcast`, `matmul`, `concatenate` or `stack`, as the function or by its name. The operands are given as the rule takes them, and `concatenate` and `stack` take `axis=` as well. `sr.library("mlx").repairs` also takes `axis=None` for `stack`, which MLX reads as 0.

Each repair is valid, and they mean different things. `a[..., None]` gives `(n, k)`. `b.swapaxes(-2, -1)` gives `(k, n)`. Without more information there is no way to choose between them. A client that knows the shape it wants, such as the declared return of a function or the argument of the next call, passes it as `expect`. Then only the repairs with that result are returned:

```python
>>> show(sr.repairs(sr.broadcast, [("n",), ("n", "k")], expect=("n", "k")))
(n, k)       operand 0: add an axis of size 1 at -1

```

An `ANY` in `expect` stands for any size, and `ANY_RUN` for any run.

## Doubts are repaired too

A matrix product of two `(n, k)` matrices is not refused. It works when `n` equals `k`, so the answer is `Unknown`. A repair that is `Known` is better than the call as written either way:

```python
>>> sr.matmul(("n", "k"), ("n", "k")).reason
'the inner sizes of the product must be equal: k and n'

>>> show(sr.repairs(sr.matmul, [("n", "k"), ("n", "k")], expect=("n", "n")))
(n, n)       operand 1: swap axes -2 and -1

>>> show(sr.repairs(sr.broadcast, [("b", "n"), ("b", "n", "k")], expect=("b", "n", "k")))
(b, n, k)    operand 0: add an axis of size 1 at -1

```

A call that is proven as written needs no edit. Its repair is the first one, with no edits:

```python
>>> sr.repairs(sr.broadcast, [("n", "k"), ("k",)], expect=("n", "k"))[0].edits
()

```

When no edit works, the answer is empty:

```python
>>> sr.repairs(sr.matmul, [(2, 3), (4, 5)])
()

```

## The edits

There are five edits:

| `kind` | The edit | In NumPy |
|---|---|---|
| `"add-axis"` | Add an axis of size 1 | `np.expand_dims(x, axis)`; `x[..., None]` for -1 |
| `"swap-axes"` | Swap two axes | `np.swapaxes(x, a, b)` |
| `"move-axis"` | Move one axis | `np.moveaxis(x, source, destination)` |
| `"drop-axis"` | Drop an axis of size 1 | `np.squeeze(x, axis)` |
| `"exchange"` | The two operands change places | `b @ a` for `a @ b`; for `matmul` only |

Each operand gets at most one edit, and a repair holds at most two. An edit never changes the number of elements, except by an axis of size 1. A `reshape` or a slice is not an edit, because either can make a wrong program run.

`exchange` is tried for `matmul` only. The other three rules give the same shape for any order of their operands.

Axes are counted on the operand they edit, as the NumPy function counts them. An axis is counted from the back, -1 being the last, because broadcasting aligns shapes at their last axis. For `"add-axis"` it is the place of the new axis in the edited operand, and for `"move-axis"` the destination is too. An axis before a [run of axes](runs.md) is counted from the front, because only the front settles it.

## What a repair proves

Every repair is a proof in the way a `Known` is. The edited call succeeds in NumPy, with the shape `result`, for every assignment of the names. When `facts=` is passed, the proof covers every assignment the facts allow. A repair that only works for some sizes is not returned.

A repair holds no edit that it does not need. If fewer of its edits give the same result, only the shorter repair is returned. Two repairs that leave the operands with the same shapes are returned once. `b @ a.T` gives the shapes of `a @ b.T`, so only the first is listed.

Two shapes that the facts make equal are one shape, here and in `expect`. Where `n == m`, `(n, m)` with its axes swapped is no new shape, and `expect=("m",)` asks for `(n,)`:

```python
>>> same = sr.Facts().equal("n", "m")
>>> show(sr.repairs(sr.broadcast, [("n",)], expect=("m",), facts=same))
(n,)         no edit
>>> show(sr.repairs(sr.matmul, [("m", "k"), ("n", "k")], expect=("n", "n"), facts=same))
(m, n)       operand 1: swap axes -2 and -1

```

The tests hold every repair to NumPy. They make each edit to real arrays with NumPy's own functions, at every assignment of small sizes to the names and of small tuples to the runs. The edited arrays must have the shapes the repair states, and the call must give its result. A second test takes a call that is one edit away from a proven one and checks that the edit is among the repairs when the proven result is expected. See [Checked against NumPy](../internals/checked-against-numpy.md#repairs).

## The order

Repairs with fewer edits come first. Among repairs with the same number of edits, those whose result keeps every name of the operands come first. After those come repairs whose result has no more axes of size 1 than an operand had. Past that, the order is the order of the search. It is not a fact about the call, and a client should not read one into it.

```python
>>> show(sr.repairs(sr.matmul, [("n", "k"), ("n", "n", "k")])[:3])
(n, k, k)    operand 0: swap axes -2 and -1
(n, n, n)    operand 1: swap axes -2 and -1
(n, n, n, 1) operand 1: add an axis of size 1 at -1

```

The first result keeps `k`. The second loses it in the product, and the third also has a new axis of size 1.

## The forgotten `np.newaxis`

Batch axes written as a run make a common bug: an axis forgotten on the operand that has one axis fewer. These are the three silent returns from [numty#411](https://github.com/sofeikov/numty/issues/411). In each, the declared return is the expected shape:

```python
>>> # def mean(n: (*Ts,), p: (*Ts, K)) -> (*Ts, K): return n * p
>>> show(sr.repairs(sr.broadcast, [("*Ts",), ("*Ts", "K")], expect=("*Ts", "K")))
(*Ts, K)     operand 0: add an axis of size 1 at -1

>>> # def logpmf(n: (*Ts,), s: (*Ts,)) -> (*Ts,): return n[..., np.newaxis] + s
>>> show(sr.repairs(sr.broadcast, [("*Ts", 1), ("*Ts",)], expect=("*Ts",)))
(*Ts,)       operand 0: drop axis -1, of size 1

>>> # def ratio(a: (*Ts, K), s: (*Ts,)) -> (*Ts, K): return a / s
>>> show(sr.repairs(sr.broadcast, [("*Ts", "K"), ("*Ts",)], expect=("*Ts", "K")))
(*Ts, K)     operand 1: add an axis of size 1 at -1

```

The first adds an axis to `n`, the second drops the extra axis, and the third adds an axis to `s`.

## Reading a repair in code

A `Repair` holds three things:

- `edits`: the edits. Edits to operands come first, each made to the operand as written. An `"exchange"`, if there is one, comes last.
- `operands`: the shapes after the edits, in the order the call takes them.
- `result`: the proven shape of the edited call.

An `Edit` is data: a `kind`, the `operand` it edits (None for `"exchange"`), and its `axes`. Its text is this library's wording, as a refusal's message is. A client writes its own. This sketch rewrites the call as NumPy code:

```python
>>> def spelled(edit, x):
...     """The operand x after one edit, as NumPy code."""
...     match edit.kind, edit.axes:
...         case "add-axis", (-1,):
...             return f"{x}[..., None]"
...         case "add-axis", (axis,):
...             return f"np.expand_dims({x}, {axis})"
...         case "swap-axes", (a, b):
...             return f"{x}.swapaxes({a}, {b})"
...         case "move-axis", (a, b):
...             return f"np.moveaxis({x}, {a}, {b})"
...         case "drop-axis", (axis,):
...             return f"{x}.squeeze({axis})"

>>> def rewrite(repair, names, call):
...     """The call with the repair made, given the operands' names and the call as a template."""
...     names = list(names)
...     for edit in repair.edits:
...         if edit.kind == "exchange":
...             names.reverse()
...         else:
...             names[edit.operand] = spelled(edit, names[edit.operand])
...     return call.format(*names)

>>> found = sr.repairs(sr.broadcast, [("*Ts",), ("*Ts", "K")], expect=("*Ts", "K"))
>>> rewrite(found[0], ["n", "p"], "{} * {}")
'n[..., None] * p'

>>> found = sr.repairs(sr.matmul, [("n", "k"), ("m", "n")], expect=("m", "k"))
>>> rewrite(found[0], ["a", "b"], "{} @ {}")
'b @ a'

```

## Under another library

`repairs` is a rule like the others, so an object of [`sr.library`](torch.md) has it, and takes its own rule or the rule's name. The repairs are then proven for that library:

```python
>>> torch = sr.library("torch")
>>> show(torch.repairs(torch.matmul, [("n", "k"), ("n", "k")], expect=("n", "n")))
(n, n)       operand 1: swap axes -2 and -1

```

## What it costs

A search tries the call once for each way of editing it: a few dozen ways for two operands of up to three axes, and some hundreds for two of four axes, because an axis can be moved to more places. Most of them put two sizes at one place that need not fit, and a look at a few sizes that the facts allow turns those away before the rule is asked. So the first take a fraction of a millisecond, and two `matmul` operands of four axes about 1 ms. [Performance](../internals/performance.md#repairs) has the timings. The search runs only when it is asked. A strict client that raises on `Refused` never needs it.

`repairs` answers for one call. Following a mistake through a chain of calls is the client's job.

## Next

- [The three answers](answers.md#the-doubts-axis-by-axis): the doubts of an `Unknown`, which say where the sizes may not fit.
- [Runs of axes](runs.md): the `*Ts` of the examples above.
- [API reference](../reference/api.md#repairs): `repairs`, `Repair` and `Edit`.
