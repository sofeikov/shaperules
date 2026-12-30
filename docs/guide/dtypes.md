# Element types

The element type of an array is what NumPy calls its dtype: `float32`, `int64`, `bool`. The functions on this page answer with the element type of a result, given the element types of the operands. They give the same [three answers](answers.md) as the shape rules, and read them from tables generated from NumPy itself.

| Function | NumPy |
|---|---|
| [`result_type`](#result_type) | `np.result_type` |
| [`can_cast`](#can_cast) | `np.can_cast`, under each casting rule |
| [`ufunc_dtype`](#ufunc_dtype), [`ufunc_dtypes`](#ufunc_dtype) | The element type an element-wise ufunc returns |
| [`reduce_dtype`](#reduce_dtype) | The element type a reduction returns |
| [`dtypes.ufunc_method_dtype`](#ufunc_method_dtype) | The element type `ufunc.reduce`, `ufunc.accumulate` and `ufunc.reduceat` return |
| [`product_dtype`](#product_dtype) | The element type `matmul`, `dot`, `vecdot`, `inner`, `outer` and `tensordot` return |

```python
>>> import shaperules as sr

```

## The fourteen types

Fourteen element types are covered. `DTYPES` lists them by their NumPy names:

```python
>>> sr.DTYPES
('bool', 'int8', 'int16', 'int32', 'int64',
 'uint8', 'uint16', 'uint32', 'uint64',
 'float16', 'float32', 'float64', 'complex64', 'complex128')

```

Anything else answers `Unknown`. That includes `datetime64`, `timedelta64`, `longdouble`, `object`, strings and structured types.

## Writing an element type

A function on this page accepts an element type in any of these ways:

- its full NumPy name, `"float32"`, with or without a leading `numpy.`;
- a NumPy dtype or scalar type, `np.dtype("float32")` or `np.float32`, when NumPy is installed, or a `torch.dtype` when torch is loaded;
- one of the Python types `int`, `float`, `complex`, `bool` or `object`, a Python number (`bool`, `int`, `float` or `complex`), or a `ZeroD`.

Types are checked exactly at the gate ([Supported arguments](../reference/arguments.md#flags-names-element-types-and-layouts)): an arbitrary object—even one with a `.name` attribute—or a NumPy scalar instance such as `np.int64(1)` raises `sr.UnsupportedArgument` rather than answering `Unknown`. A NumPy scalar type whose name is not a type's, such as `np.longlong`, reads as the dtype NumPy makes of it, `int64`. Short codes and aliases such as `"f4"` and `"double"` are not read, and neither is a dtype not in the machine's byte order, `np.dtype(">i4")` on a little-endian machine: byte order is not covered, so every answer for one is `Unknown`.

```python
>>> import numpy as np

>>> sr.result_type(np.float32, np.dtype("int8"), "numpy.int16")
Known(value='float32')
>>> sr.result_type("f4")
Unknown(reason="element type 'f4' is not covered", likely=None)

```

## result_type

[`result_type(*operands)`][shaperules.dtypes.result_type] is `np.result_type`: the element type the operands promote to. Promotion is how NumPy picks one type that can hold the values of several.

```python
>>> sr.result_type("int8", "int32").value
'int32'
>>> sr.result_type("int8", "uint8").value
'int16'
>>> sr.result_type("int32", "float32").value
'float64'
>>> sr.result_type("float32", "complex64").value
'complex64'

```

A signed and an unsigned integer of 64 bits have no integer type that holds both. NumPy promotes them to `float64`, and so does `result_type`:

```python
>>> sr.result_type("int64", "uint64").value
'float64'

```

### Python numbers

NumPy 2 treats a Python number among the operands differently from an array. The rule is NEP 50, the NumPy enhancement proposal that set the promotion rules of NumPy 2. Element types come in kinds, from lowest to highest: boolean, integer, float and complex. A Python `int`, `float` or `complex` is a weak operand. It has no element type of its own and takes the type of the array it meets, as long as that type is of its kind or a higher one. Write the Python number as itself, `300`, or as its type, `int`, when the value is not known.

```python
>>> sr.result_type("float32", float).value
'float32'
>>> sr.result_type("uint8", int).value
'uint8'
>>> sr.result_type("complex64", float).value
'complex64'

```

A Python number of a higher kind than the array lifts the result to that kind:

```python
>>> sr.result_type("int8", float).value
'float64'
>>> sr.result_type("float32", complex).value
'complex64'
>>> sr.result_type("float64", complex).value
'complex128'

```

With Python numbers alone, the answer is the default type of the highest kind among them:

```python
>>> sr.result_type(int, float).value
'float64'
>>> sr.result_type(2**70, 1).value
'int64'

```

One Python int alone is the exception. NumPy gives it the type `np.asarray` does, which depends on its value: `int64`, then `uint64` from `2**63`, and an object array, which is not covered, from `2**64`. Given the type alone, the answer is `Unknown`:

```python
>>> sr.result_type(2**63).value
'uint64'
>>> sr.result_type(int).likely
Known(value='int64')

```

Python's `bool` is not weak. NumPy treats `True` as a value of its own `bool` type, and so does `result_type`.

### More than two operands

`np.result_type` of three or more types is not what you get by promoting them two at a time. It is the smallest type every operand casts to safely, worked out over all of them at once.

```python
>>> sr.result_type("int8", "uint8", "float16").value
'float16'

```

Folding pair by pair gives a wider answer. `int8` with `uint8` is `int16`, and `int16` with `float16` is `float32`:

```python
>>> pair = sr.result_type("int8", "uint8").value
>>> pair
'int16'
>>> sr.result_type(pair, "float16").value
'float32'

```

So pass every operand to one call of `result_type`. The story of how this was found is in [Checked against NumPy](../internals/checked-against-numpy.md#promotion-is-not-a-pairwise-fold).

## can_cast

[`can_cast(source, target, casting="safe")`][shaperules.dtypes.can_cast] is `np.can_cast(source, target, casting)`: whether NumPy converts one element type to the other under a casting rule, by default its safe one.

```python
>>> sr.can_cast("int8", "int16")
Known(value=True)
>>> sr.can_cast("uint8", "int8")
Known(value=False)
>>> sr.can_cast("float64", "float32")
Known(value=False)

```

The answer is NumPy's, and NumPy's safe rule lets some integers through to a float type that cannot hold every one of their values exactly:

```python
>>> sr.can_cast("int64", "float64")
Known(value=True)

```

The other rules are NumPy's too. `"same_kind"` casts within a kind, or to a higher one, at any width: it is the rule of a ufunc's `out=` and of the in-place operators, so `a += b` raises `UFuncTypeError` for `a` of ints and `b` of floats. `"no"` and `"equiv"` cast a type only to itself, since byte order is not covered, and `"unsafe"` casts anything:

```python
>>> sr.can_cast("int64", "int8", "same_kind")
Known(value=True)
>>> sr.can_cast("float64", "int64", "same_kind")
Known(value=False)
>>> sr.can_cast("float64", "int64", "unsafe")
Known(value=True)

```

Every rule is read from one table generated from NumPy's own `can_cast`, which holds for each pair of types the strictest rule that casts it. torch's `can_cast` takes no rule, so under torch the default is torch's own rule and the others answer `Unknown`.

A Python number type answers `Unknown`. A Python number given as itself is refused, as `np.can_cast` in NumPy 2 refuses it, and so is an unknown casting rule string; a non-`str` casting rule such as `bytes` (`b"safe"`) raises `sr.UnsupportedArgument`:

```python
>>> sr.can_cast(int, "int8")
Unknown(reason='element type is not covered', likely=None)
>>> sr.can_cast(1, "int8").refusal.raises
'TypeError'
>>> sr.can_cast("int8", "int16", "nope").refusal.raises
'ValueError'

```

## ufunc_dtype

A ufunc is one of NumPy's element-by-element functions, such as `np.add`, `np.sqrt` or `np.less`. [`ufunc_dtype(name, *operands)`][shaperules.dtypes.ufunc_dtype] is the element type the ufunc returns for operands of the types given. The name is the ufunc's NumPy name.

```python
>>> sr.ufunc_dtype("add", "int8", "uint8").value
'int16'
>>> sr.ufunc_dtype("true_divide", "int32", "int32").value
'float64'
>>> sr.ufunc_dtype("less", "float32", "int64").value
'bool'
>>> sr.ufunc_dtype("sqrt", "int8").value
'float16'
>>> sr.ufunc_dtype("absolute", "complex64").value
'float32'

```

The result is not always the promoted type of the operands, as the last four show. Each ufunc has its own list of loops inside NumPy, and the answers here are read from tables that were asked of NumPy itself. [Design](../internals/design.md#tables-for-what-a-ufunc-returns) says why.

A Python number is written as its type, as in `result_type`:

```python
>>> sr.ufunc_dtype("multiply", "float32", float).value
'float32'
>>> sr.ufunc_dtype("add", "int8", float).value
'float64'

```

### Refusals

Where NumPy has no loop for the types, it raises `TypeError`, and the answer is `Refused` with the kind `no-loop`:

```python
>>> answer = sr.ufunc_dtype("subtract", "bool", "bool")
>>> answer.refusal.kind, answer.refusal.raises
('no-loop', 'TypeError')
>>> print(answer.refusal.message)
subtract has no loop for bool, bool

>>> sr.ufunc_dtype("floor", "complex64").refusal.kind
'no-loop'
>>> sr.ufunc_dtype("bitwise_and", "float32", "float32").refusal.kind
'no-loop'

```

### Ufuncs with two outputs

A few ufuncs return two arrays. [`ufunc_dtypes`][shaperules.dtypes.ufunc_dtypes] answers with a tuple, one element type per output. `ufunc_dtype` answers with the first.

```python
>>> sr.ufunc_dtypes("divmod", "int8", "int16").value
('int16', 'int16')
>>> sr.ufunc_dtypes("frexp", "float32").value
('float32', 'int32')
>>> sr.ufunc_dtypes("add", "int8", "int8").value
('int8',)

```

### Which ufuncs

Every element-wise ufunc of one or two inputs in NumPy's main namespace is in the tables, under every public name it has. `divide` and `true_divide` are both there, and so are `abs` and `absolute`. `shaperules.dtypes.ufunc_names()` lists them. The tables shipped were generated from NumPy 2.6.0 and hold 102 names.

```python
>>> names = sr.dtypes.ufunc_names()
>>> len(names)
102
>>> names[:6]
('abs', 'absolute', 'acos', 'acosh', 'add', 'arccos')

```

A name that is not in the tables answers `Unknown`. That includes the generalized ufuncs, such as `matmul`, whose operands are whole matrices and not single elements. Giving a ufunc the wrong number of operands is an error in the call and raises:

```python
>>> sr.ufunc_dtype("matmul", "int8", "int8")
Unknown(reason="ufunc 'matmul' is not covered", likely=None)

>>> sr.ufunc_dtype("add", "int8")
Traceback (most recent call last):
    ...
ValueError: add takes 2 operands, 1 given

```

### Ufuncs outside NumPy

A ufunc from another library, such as `scipy.special.erf`, is not in the tables. A client that has the library, and so NumPy, can build a table for it and register it under a dotted name:

```python
>>> import numpy as np
>>> from shaperules import dtypes

>>> table = dtypes.ufunc_table(np.logaddexp)
>>> dtypes.register_ufunc("mylib.logaddexp", table)
>>> sr.ufunc_dtype("mylib.logaddexp", "float32", "int8").value
'float32'
>>> dtypes.ufunc_arity("mylib.logaddexp")
(2, 1)

```

With SciPy installed, `dtypes.register_ufunc("scipy.special.erf", dtypes.ufunc_table(scipy.special.erf))` makes `ufunc_dtype("scipy.special.erf", ...)` answer.

[`ufunc_table(ufunc)`][shaperules.dtypes.ufunc_table] calls the ufunc on a one-element array of each of the fourteen types and on each Python number, and writes down the result types: `17 ** nin` calls, a few milliseconds for a ufunc of two inputs. Both `ufunc_table` and `register_ufunc` support 1 to 4 inputs (`dtypes.MAX_UFUNC_NIN = 4`, raising `ValueError` past 4). It needs NumPy, as [`functions.find_rule`](found-rules.md) does; nothing else in the package does. The table it returns, an [`UfuncTable`][shaperules.dtypes.UfuncTable], holds only strings and integers, so a client can store its `repr` and register it later without asking again.

[`register_ufunc(name, table)`][shaperules.dtypes.register_ufunc] makes `ufunc_dtype`, `ufunc_dtypes`, `ufunc_arity`, `ufunc_names` and `ufunc_method_dtype` answer for it: for a ufunc that is not of two inputs and one output the methods are refused, `ufunc-method`, as NumPy refuses them. `ufunc_table` refuses ufuncs whose loops are all object loops (such as those made by `np.frompyfunc`) with `ValueError`, since their result type depends on runtime Python objects rather than array element types. The registry is one for the process. A name must have a dot, so that it never meets one of NumPy's names, and a name taken already is refused unless `replace=True` is passed:

```python
>>> dtypes.register_ufunc("logaddexp", table)
Traceback (most recent call last):
    ...
ValueError: a registered ufunc has a dotted name, such as 'scipy.special.erf': 'logaddexp'
>>> dtypes.unregister_ufunc("mylib.logaddexp")

```

## reduce_dtype

[`reduce_dtype(name, dtype)`][shaperules.dtypes.reduce_dtype] is the element type a reduction or a running total returns, for the function's default arguments. It does not model the `dtype=` argument.

```python
>>> sr.reduce_dtype("sum", "int8").value
'int64'
>>> sr.reduce_dtype("sum", "uint8").value
'uint64'
>>> sr.reduce_dtype("mean", "int32").value
'float64'
>>> sr.reduce_dtype("mean", "float32").value
'float32'
>>> sr.reduce_dtype("std", "complex64").value
'float32'
>>> sr.reduce_dtype("argmax", "float32").value
'int64'
>>> sr.reduce_dtype("any", "float32").value
'bool'

```

`np.sum` of small integers returns a 64-bit integer, which is why the first answer is not `int8`.

Sixteen functions are covered:

```python
>>> sr.dtypes.reduction_names()
('all', 'any', 'argmax', 'argmin', 'count_nonzero', 'cumprod', 'cumsum', 'max',
 'mean', 'median', 'min', 'prod', 'ptp', 'std', 'sum', 'var')

```

`np.ptp` of booleans is a `TypeError` in NumPy. It is the one refusal among the reductions:

```python
>>> sr.reduce_dtype("ptp", "bool").refusal.raises
'TypeError'

```

The operand is the element type of an array. A Python number type answers `Unknown`.

## ufunc_method_dtype

[`dtypes.ufunc_method_dtype(name, dtype)`][shaperules.dtypes.ufunc_method_dtype] is the element type of `ufunc.reduce`, `ufunc.accumulate` and `ufunc.reduceat` for a ufunc of two inputs. It is a table of its own, generated from NumPy, because the answer is not that of one call of the ufunc:

```python
>>> from shaperules.dtypes import ufunc_method_dtype

>>> sr.ufunc_dtype("add", "int8", "int8").value
'int8'
>>> ufunc_method_dtype("add", "int8").value
'int64'
>>> ufunc_method_dtype("maximum", "int8").value
'int8'

```

`np.add.reduce` widens a small integer as `np.sum` does, and `np.maximum.reduce` picks an element. A ufunc whose result is another type than its operands cannot be reduced over that type:

```python
>>> ufunc_method_dtype("less", "int8").refusal.raises
'TypeError'
>>> ufunc_method_dtype("less", "bool").value
'bool'

```

One answer stands for the three methods, so where they do not agree the answer is `Unknown`, and the reason says so. In NumPy that is `np.ldexp` alone, of a `bool` array or an integer one of any type but `uint64`; under JAX it is about a third of the table ([JAX](jax.md#ufunc-methods)).

```python
>>> print(ufunc_method_dtype("ldexp", "int8").reason)
ldexp.reduce, .accumulate and .reduceat of int8 do not agree: one gives another type than the others, or refuses where they answer

```

## product_dtype

[`product_dtype(name, a, b)`][shaperules.dtypes.product_dtype] is the element type of `matmul`, `dot`, `vecdot`, `inner`, `outer` and `tensordot`. These are not element-wise, and `ufunc_dtype` does not answer for them, not even for `matmul` and `vecdot`, which NumPy implements as ufuncs. The answer is read from a table generated from NumPy, like the others:

```python
>>> sr.product_dtype("matmul", "int8", "uint8").value
'int16'
>>> sr.product_dtype("matmul", "bool", "bool").value
'bool'
>>> sr.ufunc_dtype("matmul", "int8", "uint8").reason
"ufunc 'matmul' is not covered"

```

A Python number is not weak in these functions. NumPy turns it into an array first, with the type `np.asarray` gives it, so `np.dot` of an `int8` array and a Python `int` is `int64`. A Python int from `2**63` is `uint64` there, and from `2**64` an object array, so the type `int` alone gives `Unknown`. `matmul` and `vecdot` refuse a Python number, which has no axes:

```python
>>> sr.product_dtype("dot", "int8", 5).value
'int64'
>>> sr.product_dtype("dot", "int8", 2**63).value
'float64'
>>> sr.ufunc_dtype("multiply", "int8", 5).value
'int8'
>>> sr.product_dtype("matmul", "int8", 5).refusal.kind
'matmul-scalar'

```

`matmul` and `vecdot` are ufuncs: before they look at the axes, they cast a Python int as `np.add` does, and raise `OverflowError` for one that does not fit.

The names covered are `dtypes.product_names()`.

## Shape and element type together

The two halves of the library are independent. A client that wants both for one call asks both. For `a / b`, with `a` an `int32` array of shape `(batch, 1, 3)` and `b` a `float32` array of shape `(n, 3)`:

```python
>>> shape = sr.broadcast(("batch", 1, 3), ("n", 3))
>>> dtype = sr.ufunc_dtype("true_divide", "int32", "float32")
>>> sr.fmt_shape(shape.unwrap()), dtype.unwrap()
('(batch, n, 3)', 'float64')

```

For `a.sum(axis=1)` with `a` a `uint8` array of shape `(batch, n)`:

```python
>>> shape = sr.reduce(("batch", "n"), axis=1)
>>> dtype = sr.reduce_dtype("sum", "uint8")
>>> sr.fmt_shape(shape.unwrap()), dtype.unwrap()
('(batch,)', 'uint64')

```

## Python integers by value

A Python int takes the type of the array it meets, and NumPy raises when its value does not fit: `np.uint8(1) + 300` is an `OverflowError`. An integer array to a negative integer power is a `ValueError`. Given the value, the answer says so:

```python
>>> sr.ufunc_dtype("add", "uint8", 255)
Known(value='uint8')
>>> answer = sr.ufunc_dtype("add", "uint8", 300)
>>> answer.refusal.kind, answer.refusal.raises
('int-overflow', 'OverflowError')
>>> sr.ufunc_dtype("power", "int64", -1).refusal.kind
'negative-power'

```

Given the type `int` alone, an answer that some value would change is `Unknown`. Its likely reading is the answer for a small int, and the reason says what other values give:

```python
>>> sr.ufunc_dtype("add", "uint8", int)
Unknown(reason='add with a Python int depends on its value: some give OverflowError; pass the value', likely=Known(value='uint8'))

```

Where no value changes the answer, the type is enough. A comparison takes any int, and NumPy has no loop for a bitwise operation on a float, whatever the int:

```python
>>> sr.ufunc_dtype("less", "uint8", int)
Known(value='bool')
>>> sr.ufunc_dtype("bitwise_and", "float32", int).refusal.kind
'no-loop'

```

The answers come from tables like the others. For each ufunc and each place a Python int can take, they hold what NumPy does at each edge of each type: the smallest and largest value of each integer type and one past them, 0, 1, 2 and their negatives, and the edge past which no float holds the int (`2**1024 - 2**970`). NumPy does the same between two edges, and the tests check values between and beyond them.

A Python float or complex never raises by its value: its type is enough, and the value gives the same answer.

`result_type` is `np.result_type`, which does not look at a value beside an array type: `result_type("uint8", 300)` is `uint8`. `np.where` with that value raises as `np.add` does in NumPy 2.5, and gives `uint8` in 2.1. `np.clip` ignores a bound that changes nothing (such as an upper bound of `300` on `uint8`), and raises `OverflowError` for a lower bound above the type's range (such as `300`) or an upper bound below it (such as `-1`). Their element type is `result_type`'s for a value that fits; ask `ufunc_dtype("add", ...)` whether it does.

A ufunc registered with `register_ufunc` has no table by value: a Python int there gives `Unknown`, likely the answer for a small one.

## Operators

`a + b` is not always `np.add(a, b)`. `operator=True`, on `ufunc_dtype` and `ufunc_dtypes`, asks for the operator of a ufunc that has one: `add` for `+`, `less` for `<`, `power` for `**`, `negative` for `-a`, `invert` for `~a`, `absolute` for `abs(a)` and the others. The answers come from rows of their own in the tables, asked of the operator.

In NumPy the two differ in one place. `**` sends the exponents 2, 0.5, -1 and a few others to `square`, `sqrt` and `reciprocal`, so a `bool` array to the Python int 2 is `int8`, where `np.power` gives `int64`. NumPy 2.3.0 and 2.3.1 did not send 2 to `square` for a `bool` array, and give `int64`. The rule does not know which NumPy you run, so the answer is `Unknown`, likely `int8`:

```python
>>> sr.ufunc_dtype("power", "bool", 2)
Known(value='int64')
>>> sr.ufunc_dtype("power", "bool", 2, operator=True).likely
Known(value='int8')
>>> sr.ufunc_dtype("power", "bool", 3, operator=True)
Known(value='int64')

```

NumPy 2.1 and 2.2 read more exponents by their value: a float, and an array with no axes of an integer or float type, went to `square`, `sqrt` and the others too, which keep the base's type where `power` promotes the two. Where those versions and the later ones differ the answer is `Unknown`, likely the later one:

```python
>>> sr.ufunc_dtype("power", "bool", 2.0, operator=True).likely
Known(value='float64')
>>> sr.ufunc_dtype("power", "float16", sr.dtypes.ZeroD("int16"), operator=True).likely
Known(value='float32')
>>> sr.ufunc_dtype("power", "float64", sr.dtypes.ZeroD("int16"), operator=True)
Known(value='float64')

```

Under another library they differ more: torch's functions refuse a Python number in first place, and its operators take one ([torch](torch.md)).

A ufunc with no operator, and an operator of Python numbers alone, which is Python's own, answer `Unknown`:

```python
>>> sr.ufunc_dtype("sqrt", "float32", operator=True)
Unknown(reason="ufunc 'sqrt' has no operator that is tabulated", likely=None)
>>> sr.ufunc_dtype("add", 1, 2, operator=True)
Unknown(reason="add of Python numbers alone is Python's own operator: no array is among the operands", likely=None)

```

`@` is `matmul`, which `product_dtype` answers.

## Arrays with no axes

An operand that is an array with no axes, `np.array(3)`, is written `sr.dtypes.ZeroD("int64")`, in `ufunc_dtype`, `ufunc_dtypes`, `result_type` and `product_dtype`. `ZeroD(dtype)` validates `dtype` at construction: it accepts only an array element type (`str`, `bool`, `object`, a NumPy or torch dtype, or a NumPy scalar type), raising `sr.UnsupportedArgument` for a Python value such as `300`, a weak number type such as `int`, or another `ZeroD`. NumPy promotes a 0-d array as any array of its type, so the answer is the one for the type; it is not a Python number, and is not judged by its value:

```python
>>> zero = sr.dtypes.ZeroD("int64")
>>> sr.ufunc_dtype("add", "int8", zero)
Known(value='int64')
>>> sr.result_type("int8", zero)
Known(value='int64')

```

`matmul` and `vecdot` refuse an operand with no axes, as the shape rules do, and the other products take it:

```python
>>> sr.product_dtype("matmul", "int8", zero).refusal.kind
'matmul-scalar'
>>> sr.product_dtype("dot", "int8", zero)
Known(value='int64')

```

A NumPy scalar, `np.float32(1)` or `np.True_`, is not an array with no axes, and has no spelling: it mostly promotes as an array of its type, but `np.float64` is also a Python `float`, so `1j + np.float64(1)` is a Python `complex`, and `**` with the Python int 2 is `power` for a scalar where it is `square` for a 0-d array, so `np.True_ ** 2` is `int64` and `np.array(True) ** 2` is `int8`.

The spelling exists for the libraries where it matters: torch reads a 0-d tensor below every tensor with axes ([torch](torch.md)).

## Under JAX and torch

The functions on this page answer for NumPy. [`sr.library("jax")`](jax.md) and [`sr.library("torch")`](torch.md) have each of them under the same name, answering from tables generated from that library. The same three questions:

=== "NumPy"

    ```python
    >>> sr.result_type("int64", "float32").value
    'float64'
    >>> sr.ufunc_dtype("true_divide", "int32", "int32").value
    'float64'
    >>> sr.reduce_dtype("sum", "int8").value
    'int64'

    ```

=== "JAX"

    ```python
    >>> jax = sr.library("jax")
    >>> jax.result_type("int64", "float32").value
    'float32'
    >>> jax.ufunc_dtype("true_divide", "int32", "int32").value
    'float32'
    >>> jax.reduce_dtype("sum", "int8").value
    'int32'

    ```

=== "torch"

    ```python
    >>> torch = sr.library("torch")
    >>> torch.result_type("int64", "float32").value
    'float32'
    >>> torch.ufunc_dtype("true_divide", "int32", "int32").value
    'float32'
    >>> torch.reduce_dtype("sum", "int8").value
    'int64'

    ```

JAX here is in its default 32-bit mode. Each library has element types of its own beside NumPy's fourteen, listed in its `dtypes.DTYPES`.

## The platform

The table answers hold for operands with at least one element: a refusal of an element type or value (such as `int64 ** -1`, `int64 // 0`, or torch `uint32` `matmul`) may not apply to an empty array, which can return an array instead.

The integer results `int64` and `uint64` in the tables are those of a 64-bit platform, where NumPy's default integer has 64 bits. The other limits are in [Limitations and roadmap](../internals/limitations.md).

## Next

- [Shape rules](shape-rules.md): the shape of the same calls.
- [JAX](jax.md) and [torch](torch.md): where their element types differ from NumPy's.
- [API reference](../reference/api.md#element-types): each function's signature and arguments.
- [Checked against NumPy](../internals/checked-against-numpy.md): how every cell of the tables is compared with the NumPy call it stands for.
