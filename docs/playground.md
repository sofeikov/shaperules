---
title: Playground
description: Run shaperules in your browser, with nothing to install. The library is pure Python with no dependencies, and this page runs it on Pyodide.
hide:
  - navigation
  - toc
---

# Playground

shaperules is pure Python and installs nothing else, so this page runs it in your browser. Pick an example or write your own, and press Run. The first run fetches Python, then every run is quick and nothing you type leaves the page.

<div id="sr-play" class="sr-play"><noscript>The playground runs Python in the browser and needs JavaScript. The examples below are the ones it starts from, with their output.</noscript></div>

The editor takes plain Python, as a file holds it. The output is what a console would print: the value of each expression after its line. `import numpy` works too, and is fetched only when the code asks for it. Copy link puts the code in the link itself, to send to someone.

## Examples to start from

These are the examples the buttons above load. They are tested like every other example on this site, and each has a Run button of its own.

```python title="Sizes as names"
>>> import shaperules as sr
>>> sr.broadcast((8, 1, 3), (5, 3))
Known(value=(8, 5, 3))
>>> sr.fmt_shape(sr.matmul(("batch", "n", 64), (64, 10)).unwrap())
'(batch, n, 10)'
>>> sr.fmt_shape(sr.index(("n", 3), slice(None, None, 2)).unwrap())
'((n+1)//2, 3)'
>>> sr.fmt_shape(sr.concatenate([("n", 3), ("m", 3)], axis=0).unwrap())
'(m+n, 3)'
>>> sr.fmt_shape(sr.matmul(("*B", "n", 64), (64, 10)).unwrap())
'(*B, n, 10)'
>>> sr.matmul((2, 3), (4, 5)).refusal.message
'matmul: shapes (2, 3) and (4, 5) do not align: the last axis of the first must equal the last-but-one of the second'

```

```python title="A doubt, and a fact that settles it"
>>> import shaperules as sr
>>> doubt = sr.reshape(("batch", 28, 28), ("batch", -1))
>>> doubt.reason
'reshape: batch must not be 0 for -1 to have a value'
>>> print(doubt.cases.valid)
batch >= 1
>>> sr.fmt_shape(doubt.likely.value)
'(batch, 784)'
>>> known = sr.Facts().at_least("batch", 1)
>>> sr.fmt_shape(sr.reshape(("batch", 28, 28), ("batch", -1), facts=known).unwrap())
'(batch, 784)'

```

```python title="Repairs"
>>> import shaperules as sr
>>> sr.broadcast(("n",), ("n", "k")).reason
'sizes at axis -1 must be equal or 1: n and k'
>>> for repair in sr.repairs(sr.broadcast, [("n",), ("n", "k")]):
...     print(f"{sr.fmt_shape(repair.result):12} {repair}")
(n, k)       operand 0: add an axis of size 1 at -1
(n, k, n)    operand 1: add an axis of size 1 at -1
(k, n)       operand 1: swap axes -2 and -1
(n, n, k)    operand 0: add an axis of size 1 at -1; operand 1: add an axis of size 1 at -2
(1, n, k)    operand 0: add an axis of size 1 at -1; operand 1: add an axis of size 1 at -3
>>> [str(r) for r in sr.repairs(sr.broadcast, [("n",), ("n", "k")], expect=("n", "k"))]
['operand 0: add an axis of size 1 at -1']

```

```python title="Three libraries"
>>> import shaperules as sr
>>> jax, torch = sr.library("jax"), sr.library("torch")
>>> for name, rules in [("numpy", sr), ("jax", jax), ("torch", torch)]:
...     print(f"{name:6}", rules.result_type("int64", "float32").value, rules.reduce_dtype("sum", "int8").value)
numpy  float64 int64
jax    float32 int32
torch  float32 int64
>>> sr.squeeze((3, 4), 0).refusal.raises
'ValueError'
>>> torch.squeeze((3, 4), 0)
Known(value=(3, 4))
>>> torch.index((5,), slice(None, None, -1)).refusal.message
'step must be greater than zero'

```

```python title="Layouts"
>>> import shaperules as sr
>>> from shaperules import layout
>>> a = layout.c_order(("n", 4))
>>> layout.text(a)
'shape (n, 4), strides (4, 1), offset 0'
>>> layout.text(layout.transpose(a).unwrap())
'shape (4, n), strides (1, 4), offset 0'
>>> layout.text(layout.index(a, (slice(None, None, -1), 2)).unwrap())
'shape (n,), strides (-4,), offset 4*n-2'

```

```python title="Found rules"
>>> import numpy as np
>>> from shaperules import functions
>>> functions.find_rule(np.kron, (2, 2)).results
(('a0*b0', 'a1*b1'),)
>>> functions.find_rule(np.fft.rfft, (2,)).results
(('a0', 'a1//2+1'),)
>>> functions.find_rule(np.triu_indices, (None,), dtypes=()).results
(('(a*a+a)//2',), ('(a*a+a)//2',))

```

## How it runs

The page loads [Pyodide](https://pyodide.org/), CPython compiled to WebAssembly, from a CDN the first time you press Run, and never before. It then unpacks shaperules as it is at the commit this site was built from, not the release on PyPI, so what runs here is what these pages describe. NumPy is not needed and is not loaded, unless your code imports it: the last example does, to find a rule by calling a NumPy function.

The same machinery is behind the Run button of every example on the other pages and behind the widget of the [home page](index.md). Each Run starts from a clean namespace and runs the page's examples from the top down to the one asked for, since an example may use a name an earlier one made.
