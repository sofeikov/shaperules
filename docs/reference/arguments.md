# Supported arguments

Every rule checks the form of each argument before it reads any of them. This page lists the forms each kind of argument takes. Every other form is unsupported: the rule raises `sr.UnsupportedArgument`, whatever NumPy, torch or JAX would do with it.

The forms are the ones people write: ints, tuples, lists, NumPy integers, formulas and the arrays NumPy hands back. Reading every object a library happens to accept would mean modelling each library's conversions (`int()`, `operator.index`, `np.asarray`, truth values, iteration) version by version, and that kept giving wrong answers for spellings nobody uses ([#186](https://github.com/sofeikov/shaperules/issues/186)).

## The exception

`sr.UnsupportedArgument` is a `TypeError`. It is about the call to shaperules, not a claim that the library raises, so it is never a `Refused`. Its message names the rule, the argument, the forms that argument takes and the type given, and its attributes `rule` and `argument` name the first two.

```python
>>> import shaperules as sr
>>> sr.repeat((3,), 2.0)
Traceback (most recent call last):
    ...
shaperules.outcome.UnsupportedArgument: repeat: repeats must be a count (an int, a NumPy integer, a 0-d integer array, or a size such as 'k'), or a tuple, list or 1-d integer array of them, not float 2.0
>>> try:
...     sr.reduce((2, 3), axis={0})
... except sr.UnsupportedArgument as error:
...     print(error.rule, error.argument)
reduce axis

```

A value of a supported form that the library refuses is still answered: an axis out of range is `Refused`, as NumPy raises for it, and `argmax` given a tuple of axes is `Refused` too, since NumPy takes one axis there.

```python
>>> sr.reduce((2, 3), axis=5).refusal.kind
'axis-out-of-range'
>>> sr.reduce_shape("argmax", (2, 3), (0,)).refusal.kind
'axis-not-integer'

```

## Integers

An integer is a Python `int`, a NumPy integer scalar (`np.int64(1)`, `np.uint8(1)`), or an integer array with no axes (`np.array(1)`). The types are checked exactly: a `bool`, an `int` subclass such as an `IntEnum` member, a float, a `Fraction`, a `Decimal` and an object that has only `__index__` are not integers here.

- `n` of `diff`, and the `rank` of `normalize_axis` and `normalize_axes`, are one integer.

## Sizes and shapes

A size is an integer, a formula as text (`"n"`, `"2*n + 1"`), a form made by `sr.dim` or `sr.sym`, or `sr.ANY`.

- A shape is a `tuple` or a `list` of sizes, with at most one run of axes such as `"*B"`, or the same as text such as `"(n, 3)"`. A `torch.Size` is a shape too. A `range`, a namedtuple, a generator, a set and a NumPy array are not.
- `shapes` of the joins and stacks (`concatenate`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack`) and the `operands` of `repairs` are a `tuple` or a `list` of shapes.
- An operand of `broadcast` and `broadcast_arrays` is a shape, one integer, or an integer array with one axis, as NumPy's `broadcast_shapes` takes them. An operand of `function_shape` is a shape or a size.
- A new shape, `newshape` of `reshape`, `target` of `broadcast_to` and `new_shape` of `like` (or `None` there), is one size, a `tuple` or a `list` of sizes, an integer array with one axis, or text.
- `a_min` and `a_max` of `clip`, `prepend` and `append` of `diff`, and `expect` of `repairs` are a shape or `None`.
- `a` and `b` of `broadcast_pair` and `match_pair`, and `size` of `slice_length`, are one size.

## Axes

Every argument that names axes, `axis`, `axes` of `transpose`, `source` and `destination` of `moveaxis`, and `axis1` and `axis2` of `swapaxes`, is `None`, an integer, or a `tuple` or a `list` of integers, or an integer array with one axis. Whether a function takes `None` or several axes is the library's to decide: the form is supported everywhere, and a function that refuses it answers `Refused`.

## Counts, widths and positions

- `repeats` of `repeat` and `reps` of `tile` are a count, or a `tuple`, a `list` or an integer array with one axis of counts. A count is an integer or a size.
- `pad_width` of `pad` is a width, a `tuple` or a `list` of widths or of pairs of widths, or an integer array with at most two axes. A width is an integer or a size.
- `kth` of `partition` and `argpartition` is an integer, or a `tuple`, a `list` or an integer array with one axis of integers.
- `axes` of `tensordot` is an integer, the count; a pair of the axes of each operand, each an integer or a `tuple` or a `list` of integers; or an integer array with at most two axes.

## Index keys

`key` of `index` is an index item or a `tuple` of them. An item is an integer, a `bool` or a NumPy bool, `None`, `...`, a `slice`, an `IntArray`, a `Mask`, or a `list` of integers and bools, which may hold more lists. The start, stop and step of a `slice` are `None`, integers, forms or `sr.ANY`; `item` of `slice_length` is such a slice. A NumPy array with axes is written `IntArray(shape)` or `Mask(shape)`, and a `range`, a float or a list that holds a slice, `None` or `...` is not an item.

## Flags and names

- `keepdims` of the reductions, `needs_elements` and `scalar_axis` of `reduce`, and `operator` of `ufunc_dtype` and `ufunc_dtypes` are a `bool` or a NumPy bool, nothing else: not `0`, `1`, `None` or an array.
- The name of a reduction in `reduce_shape`, the `name` of `function_shape` and `mode` of `pad` are a `str`.
- `rule` of `repairs` is a rule's name as a `str`, or the rule itself.
- The `mask` of `argwhere`, `nonzero` and `flatnonzero` is a `Mask`.

## Read by the rule itself

Some arguments are not checked by form, because what reads them already takes or refuses each value: `facts` (a `Facts` or `None`, `TypeError` otherwise), the element types and function names of the element-type rules, which the library's tables answer for, the `casting` of `can_cast`, and the `settings` of `function_shape`, which are compared by value and never read.

The rules hand each value on as it was given: a list stays a list and an array an array, since the libraries read them differently (NumPy's reductions written in C take several axes only as a tuple, JAX hashes its static arguments, torch takes no NumPy array for one axis). The helpers that are not rules, such as `sr.dim`, `sr.shape` and `sr.as_shape`, are not checked this way.
