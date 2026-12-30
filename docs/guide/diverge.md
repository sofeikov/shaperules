# Cross-library divergence

`sr.diverge` and `sr.diverge_chain` compare any two `sr.library(...)` profiles on a specific symbolic call or `Chain`, under your `Facts`. Instead of repeating a static table of backend quirks, they evaluate both `Dialect`s, intersect their `Unknown.cases` splits, classify every satisfiable cell, and synthesize a minimal concrete assignment (`dict[str, int]`) via Z3 for every disagreeing or bug-risk regime.

```python
>>> import shaperules as sr
>>> from shaperules.chains import Chain, Ref, Step

```

## Comparing one call

Indexing `(n, 4)` at `5` splits differently in NumPy and JAX because JAX clamps out-of-bounds indices on non-empty axes and records its `IndexError` as `Exception`:

```python
>>> report = sr.diverge("numpy", "jax", "index", ("n", 4), 5)
>>> for regime in report.regimes:
...     print(regime.when, regime.kind, regime.witness)
n >= 6 agree None
n >= 1 and n <= 5 crash {'n': 1}
n == 0 exception {'n': 0}
>>> print(report.agree_guard)
n >= 6

```

Passing `Facts` prunes unreachable regimes and turns agreement into a proof:

```python
>>> sr.diverge("numpy", "jax", "index", ("n", 4), 5, facts=sr.Facts().at_least("n", 6)).agrees
True
>>> sr.diverge("numpy", "torch", "squeeze", ("B", 3), 0, facts=sr.Facts().equal("B", 1)).agrees
True

```

Silent shape and dtype disagreements are classified directly without installing any other library:

```python
>>> sr.diverge("numpy", "torch", "reduce_shape", "sum", ("B", "T"), axis=()).regimes[0].kind
<DivergenceKind.SILENT_SHAPE: 'silent-shape'>
>>> sr.diverge("numpy", "jax", "ufunc_dtype", "true_divide", "int32", "int32").regimes[0].kind
<DivergenceKind.SILENT_DTYPE: 'silent-dtype'>

```

## Reading the report

`DivergenceReport` holds `regimes`, a tuple of `Regime(when, kind, left, right, witness, step)`, and `complete`, which is `True` only when no regime hit `UNPROVEN`. Its properties `agrees`, `agree_guard`, and `divergences` summarize the result. Each `Regime.kind` is one of:

- `agree`: both libraries are proven identical across the regime (`witness` is `None`).
- `crash`: one library succeeds and the other refuses.
- `silent-shape`: both libraries succeed with different shapes or sizes.
- `silent-dtype`: both libraries succeed with different element-type results.
- `exception`: both libraries refuse with different exception classes.
- `library-bug`: at least one library hits a known bug guard (`Dialect.bugs`) or an `UNKNOWN_BY_DESIGN` entry.
- `unproven`: equivalence could not be proven (an unmodelled rule, an `Unknown` without `cases`, `ANY`, or a solver/path budget limit).

When one library returns a partial bug-risk `Unknown` without `cases` and the other splits into `cases`, `sr.diverge` re-evaluates the unsplit library under each case's `facts_part`. For example, JAX's `pad(..., mode="mean")` bug applies only when the axis can be empty:

```python
>>> pad_report = sr.diverge("numpy", "jax", "pad", ("n",), 1, mode="mean")
>>> for regime in pad_report.regimes:
...     print(regime.when, regime.kind, regime.witness)
n >= 1 agree None
n == 0 library-bug {'n': 0}

```

## Comparing a chain

`sr.diverge_chain` walks a `Chain` in lock step under both libraries, advancing only agreeing `Known` paths. Earlier steps prune unreachable regimes, and each diverging regime records the exact zero-based index of the first diverging step with a minimal concrete witness that passes every earlier step on both libraries:

```python
>>> chain = Chain(
...     inputs={"x": ("B", "T", "D"), "w": ("D", "K")},
...     steps=[
...         Step("reshape", Ref("x"), ("B*T", -1)),
...         Step("matmul", Ref(0), Ref("w")),
...         Step("reduce_shape", "sum", Ref(1), axis=()),
...     ],
... )
>>> for regime in sr.diverge_chain("numpy", "torch", chain).regimes:
...     print(regime.step, regime.when, regime.kind, regime.witness)
0 B*T == 0 exception {'B': 0, 'D': 0, 'K': 0, 'T': 0}
2 B*T >= 1 silent-shape {'B': 1, 'D': 0, 'K': 0, 'T': 1}
>>> sr.diverge_chain("numpy", "array-api-strict", chain).agrees
True

```
