# shaperules

[![CI](https://github.com/sofeikov/shaperules/actions/workflows/ci.yml/badge.svg)](https://github.com/sofeikov/shaperules/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/shaperules)](https://pypi.org/project/shaperules/) ![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue) ![MIT licence](https://img.shields.io/badge/license-MIT-green)

NumPy's shape and dtype rules as a pure-Python library with no dependencies. Give a rule the shapes of the operands and it answers with the shape of the result, without NumPy installed and without running anything.

A size is an integer, a formula over names such as `n` or `2*n+1`, or unknown. Every rule answers one of three things:

- `Known(value)`: the result, proven for every value the names can take.
- `Refused(refusal)`: NumPy raises, for every value the names can take.
- `Unknown(reason, likely)`: it depends on sizes the rule was not told. `likely` is a best reading for a caller that wants one, and is not a proof.

```python
>>> import shaperules as sr

>>> sr.broadcast((8, 1, 3), (5, 3))
Known(value=(8, 5, 3))

>>> product = sr.matmul(("batch", "n", 64), (64, 10))
>>> sr.fmt_shape(product.value)
'(batch, n, 10)'

>>> refused = sr.matmul((2, 3), (4, 5))
>>> refused.refusal.kind, refused.refusal.raises
('matmul-core', 'ValueError')

>>> doubt = sr.broadcast(("n",), (3,))
>>> doubt.reason
'sizes at axis -1 must be equal or 1: n and 3'
>>> doubt.likely
Known(value=(3,))
>>> print(doubt.cases.valid)
n == 3 or n == 1

```

The last call is valid when `n` is 3 or 1 and raises in NumPy otherwise, so nothing is proven. A caller that must agree with NumPy exactly acts on `Known` and `Refused` and asks NumPy for the rest. A caller such as a type checker can carry on with `likely`. Some rules also give the cases as data: `cases.valid` is the condition under which NumPy does not raise, printed as Python, for a run-time guard.

When a call is refused or in doubt, `repairs` finds the small edits of its operands after which it is proven, such as an axis that was not added:

```python
>>> [str(r) for r in sr.repairs(sr.broadcast, [("n",), ("n", "k")], expect=("n", "k"))]
['operand 0: add an axis of size 1 at -1']

```

Element types (dtypes) work the same way:

```python
>>> sr.result_type("int8", "uint8").value
'int16'
>>> sr.result_type("float32", float).value
'float32'
>>> sr.ufunc_dtype("true_divide", "int32", "int32").value
'float64'
>>> sr.ufunc_dtype("subtract", "bool", "bool").refusal.raises
'TypeError'

```

Documentation: [sofeikov.github.io/shaperules](https://sofeikov.github.io/shaperules/)

## Install

```sh
pip install shaperules
```

```sh
uv add shaperules
```

It needs Python 3.11 or later and installs nothing else.

## What is covered

These rules are covered. Each one takes shapes or element types and answers with a shape, a size or an element type.

| Area | Rules | NumPy calls they stand for |
|---|---|---|
| Broadcasting | `broadcast`, `broadcast_pair`, `match_pair` | `np.broadcast_shapes`, and so the shape of any element-wise operation |
| Matrix product | `matmul` | `a @ b`, `np.matmul` |
| Reductions | `reduce`, `reduce_shape`, `arg_reduce`, `cumulative` | `np.sum`, `np.prod`, `np.any`, `np.max`, `np.min`, `np.argmax`, `np.cumsum` and the like. `reduce_shape` takes the reduction's name and knows what each of 31 of them refuses |
| Reordering axes | `transpose`, `swapaxes`, `moveaxis` | `a.T`, `np.transpose`, `np.swapaxes`, `np.moveaxis` |
| Adding and removing axes | `squeeze`, `expand_dims` | `np.squeeze`, `np.expand_dims` |
| Regrouping elements | `reshape` (with `-1`), `concatenate`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack` | `np.reshape`, `np.concatenate`, `np.stack`, `np.hstack`, `np.vstack`, `np.dstack`, `np.column_stack` |
| Other products | `dot`, `inner`, `outer`, `tensordot`, `vecdot` | `np.dot`, `np.inner`, `np.outer`, `np.tensordot`, `np.vecdot` |
| Broadcasting functions | `broadcast_to`, `broadcast_arrays`, `where`, `clip` | `np.broadcast_to`, `np.broadcast_arrays`, `np.where`, `np.clip` |
| Other functions | `pad`, `tile`, `repeat`, `diff`, `partition`, `argpartition`, `searchsorted`, `like`, `function_shape` | `np.pad`, `np.tile`, `np.repeat`, `np.diff`, `np.partition`, `np.argpartition`, `np.searchsorted`, `np.zeros_like` and the other `_like` functions; `function_shape` answers for a function with no rule of its own, from a rule found by calling it |
| Indexing | `index`, `slice_length`, `IntArray`, `Mask`, `nonzero`, `flatnonzero`, `argwhere` | `a[key]` where the key holds integers, slices, `None`, `...`, index arrays, boolean masks, lists and bools; `np.nonzero`, `np.flatnonzero`, `np.argwhere` |
| Element types | `result_type`, `can_cast`, `ufunc_dtype`, `ufunc_dtypes`, `reduce_dtype`, `product_dtype` | `np.result_type`, `np.can_cast`, the result type of every element-wise ufunc of one or two inputs, of sixteen reductions, and of `matmul`, `dot`, `vecdot`, `inner`, `outer` and `tensordot` |

Beyond the rules: `repairs` gives the edits that make a refused call answer, `layout` gives the strides of a result, its contiguity and whether `reshape` copies, and `library` gives every rule answering for one library: `sr.library("jax")` answers for JAX in its default 32-bit mode, its shapes, element types and exceptions, and `sr.library("jax", x64=True)` for its 64-bit mode, and `sr.library("torch")` for torch, without either installed. See [JAX](https://sofeikov.github.io/shaperules/guide/jax/) and [torch](https://sofeikov.github.io/shaperules/guide/torch/).

Fourteen element types are covered: `bool`, `int8` to `int64`, `uint8` to `uint64`, `float16` to `float64`, `complex64` and `complex128`. A Python `int`, `float` or `complex` among the operands is promoted the way NumPy 2 promotes a Python number (NEP 50). Given by its value, a Python int is checked as NumPy checks it: `np.uint8(1) + 300` is an `OverflowError`.

Each rule is described with examples in the [guide to the shape rules](https://sofeikov.github.io/shaperules/guide/shape-rules/) and the [guide to element types](https://sofeikov.github.io/shaperules/guide/dtypes/).

## How it is checked

NumPy is not needed to use shaperules. It is used by the tests, where it is the reference every answer is held against.

- **Shape rules.** [Hypothesis](https://hypothesis.readthedocs.io/) draws shapes whose sizes are formulas over a few names. The test asks the rule, then makes the real NumPy call for every assignment of the sizes 0 to 3 to those names. A `Known` answer must be NumPy's shape every time. A `Refused` answer must be an exception of the named class every time.
- **Decided, for three rules.** For `broadcast`, `index` with integers and slices, and `reduce`, the test also computes from each question a finite set of assignments, past the sizes 0 to 3 where the question needs it, on which agreeing with NumPy is proven to mean agreeing at every assignment. The one thing trusted is a line per NumPy call saying what it compares, tested on its own at sizes up to 1000. See [From tested to proven](https://sofeikov.github.io/shaperules/internals/deciding/).
- **Element types.** Promotion is compared with `np.result_type` for every single operand, every pair, every triple of different operands, and every combination of four array types. Every cell of every ufunc table and every reduction is compared with the NumPy call it stands for.
- **The tables.** What a ufunc returns for each pair of element types is read from tables generated from NumPy by `tools/generate_tables.py`. A test generates them again on the NumPy under test and fails on any difference.
- **Versions.** CI runs the suite on NumPy 2.1, the oldest version modelled, and on the latest, and installs the wheel into an environment with no NumPy to check that it answers there.
- **The examples.** Every example in this README and in the documentation is run by the test suite.

The full account is in [Checked against NumPy](https://sofeikov.github.io/shaperules/internals/checked-against-numpy/).

## Status and limits

The following are not modelled:

- `einsum`, `numpy.linalg`, `numpy.fft` and the functions that build arrays.
- Element types outside the fourteen, such as `datetime64`, `longdouble` and `object`. A rule given one answers `Unknown`.

A shape can hold one run of axes of unknown length, `(*B, n, 3)`. That is a trial: `broadcast`, `broadcast_to`, `broadcast_arrays`, `where`, `clip`, `matmul`, `dot`, `inner`, `outer`, `vecdot`, `tensordot`, the reductions, `index` with `...`, the axis movers, `stack` and `concatenate` take runs, and the other rules answer `Unknown` for one.

A refusal's message is written by shaperules and is not NumPy's message. The list with details is in [Limitations and roadmap](https://sofeikov.github.io/shaperules/internals/limitations/).

## Where it comes from

The rules were extracted from [numty](https://github.com/sofeikov/numty), a mypy plugin that checks NumPy shapes statically, so that clients other than a type checker can use them. numty imports its size algebra and its dtype promotion from shaperules. A second client is the lazy layer of [hotkernels](https://github.com/sofeikov/hotkernels), which needs the shape and element type of a NumPy call at run time without computing it. Its prototype, `prototypes/lazy/`, takes the shape of each call it defers from shaperules' rules; the lazy layer is not yet part of a released hotkernels.

## Documentation

- [Get started](https://sofeikov.github.io/shaperules/get-started/)
- [Sizes](https://sofeikov.github.io/shaperules/guide/sizes/): integers, names, formulas and the unknown size
- [The three answers](https://sofeikov.github.io/shaperules/guide/answers/)
- [Repairs](https://sofeikov.github.io/shaperules/guide/repairs/): the edits after which a refused or doubtful call is proven
- [Found rules](https://sofeikov.github.io/shaperules/guide/found-rules/): a rule for a function with none, found by calling it on small shapes
- [JAX](https://sofeikov.github.io/shaperules/guide/jax/): the rules answering for JAX, in its 32-bit and 64-bit modes
- [torch](https://sofeikov.github.io/shaperules/guide/torch/): the rules answering for torch
- [Writing a client](https://sofeikov.github.io/shaperules/guide/clients/): a run-time client and a static one
- [API reference](https://sofeikov.github.io/shaperules/reference/api/) and [the list of refusals](https://sofeikov.github.io/shaperules/reference/refusals/)
- [Design](https://sofeikov.github.io/shaperules/internals/design/)
- [Development](https://sofeikov.github.io/shaperules/contributing/)

## Licence

MIT. See [LICENSE](LICENSE).
