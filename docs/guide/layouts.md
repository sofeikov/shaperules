# Layouts

A shape says what an array holds. A layout says where each element lies in
memory: a client that plans loops before the arrays exist, or that wants to
know whether a call copies, needs that too. The module `shaperules.layout`
follows a layout through the calls that make views, with the same three
answers as the shape rules.

```python
>>> import shaperules as sr
>>> from shaperules import layout

```

## A layout

A [`Layout`][shaperules.layout.Layout] is a shape, one stride per axis and an offset. All
three count elements, not bytes, and all are sizes, so they can be formulas
over names. The element at index `(i, j)` lies at
`offset + i * strides[0] + j * strides[1]` in the buffer.

[`c_order(shape)`][shaperules.layout.c_order] is the layout of a new array: `np.zeros`, `np.empty`,
`np.arange(...).reshape(...)`, and every copy NumPy makes. `f_order` is the
Fortran one.

```python
>>> a = layout.c_order(("n", 4))
>>> layout.text(a)
'shape (n, 4), strides (4, 1), offset 0'

```

A layout claims where each element lies, and nothing else. The stride of an
axis of length 1 is never used to find an element, and neither is anything
about an array with no elements. NumPy gives those values that depend on how
the array was made, and they are not part of an answer.

## Views

Basic indexing and the calls that move axes give views: the same buffer,
another layout.

| Rule | NumPy |
|---|---|
| `layout.index(a, key)` | `a[key]` for integers, slices, `None` and `...` |
| `layout.transpose(a, axes)` | `np.transpose`, `a.T` |
| `layout.swapaxes(a, i, j)` | `np.swapaxes` |
| `layout.moveaxis(a, source, destination)` | `np.moveaxis` |
| `layout.expand_dims(a, axis)` | `np.expand_dims`, `a[None]` |
| `layout.squeeze(a, axis)` | `np.squeeze` |

```python
>>> layout.text(layout.transpose(a).unwrap())
'shape (4, n), strides (1, 4), offset 0'
>>> layout.text(layout.index(a, (slice(None, None, -1), 2)).unwrap())
'shape (n,), strides (-4,), offset 4*n-2'

```

Each answers as its shape rule does where NumPy raises, and `Unknown` where
the shape rule does. A slice can also leave where its first element lies in
doubt: `a[-5:]` starts at `n - 5` only when `n` is at least 5.

When an integer indexes every axis, NumPy gives the element itself, not a
view. The answer is then a layout of shape `()` whose offset is where that
element lies.

## Contiguity

[`c_contiguous(a)`][shaperules.layout.c_contiguous] and [`f_contiguous(a)`][shaperules.layout.f_contiguous] are
`a.flags.c_contiguous` and `a.flags.f_contiguous`. An array with no
elements is contiguous, and the axes of length 1 are skipped, as NumPy does.
A transposed matrix is not C-contiguous unless one of its sizes is 1:

```python
>>> t = layout.transpose(a).unwrap()
>>> layout.c_contiguous(t)
Unknown(reason='the stride 4 must be 1 or the size n must be 1; the stride 1 must be n or the size 4 must be 1', likely=Known(value=False))
>>> layout.c_contiguous(t, facts=sr.Facts().at_least("n", 2))
Known(value=False)
>>> layout.f_contiguous(t)
Known(value=True)

```

## Reshape: a view or a copy

[`reshape(a, newshape)`][shaperules.layout.reshape] says what `np.reshape` gives, in C order: a
view of the same buffer, or a copy in a new one. The answer is a
[`Reshaped`][shaperules.layout.Reshaped]: whether it is a view, and its layout. A contiguous
array always gives a view:

```python
>>> layout.reshape(a, (2, -1)).unwrap().view
True

```

Otherwise it follows NumPy's procedure. The old and new axes are matched in
groups whose sizes multiply to the same number. The old axes of each group
must lie as they would in C order, and then the new axes take their strides
from them. Every other second row of a `(6, 4)` array can be split, but not
flattened:

```python
>>> b = layout.index(layout.c_order((6, 4)), slice(None, None, 2)).unwrap()
>>> layout.text(b)
'shape (3, 4), strides (8, 1), offset 0'
>>> layout.text(layout.reshape(b, (3, 2, 2)).unwrap().layout)
'shape (3, 2, 2), strides (8, 2, 1), offset 0'
>>> layout.reshape(b, (12,)).unwrap().view
False

```

Whether a size is 1 changes which axes NumPy works with, so a name that may
be 1 leaves the answer `Unknown`. Its likely reading is the answer when every
name is at least 2, and a [fact](facts.md) makes it a proof:

```python
>>> layout.ravel(t).likely.value.view
False
>>> layout.ravel(t, facts=sr.Facts().at_least("n", 2)).unwrap().view
False

```

`ravel(a)` is `reshape(a, -1)`.

## Not yet covered

The layout of an element-wise result (`order="K"`), whether two views of one
buffer overlap, reshaping in Fortran order, and strides in bytes are not
covered yet. [Layouts: design](../internals/layouts.md) says how they would
fit.
