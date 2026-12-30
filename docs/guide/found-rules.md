# Found rules

Every other rule in this library is written by hand, and NumPy is larger than the hand-written list. A function with no rule, NumPy's or another library's, can still get one: `find_rule` calls it on small shapes, fits a formula to each axis of the result, and holds the formula to the function on sizes the fit never saw. The rule it finds is data. `register` makes `function_shape` answer from it, and that needs no NumPy.

!!! warning "Evidence, not a proof"

    A found rule says what the function did at a few thousand sizes. Its answer is always `Unknown`, with the formula as the likely reading. [What a found rule means](#what-a-found-rule-means) gives the limits.

Finding a rule needs NumPy, as the function is called. Answering from one does not.

```python
>>> import numpy as np
>>> import shaperules as sr
>>> from shaperules import functions

```

## Finding a rule

[`find_rule(function, ranks)`][shaperules.functions.find_rule] takes the function and the number of axes of each operand:

```python
>>> rule = functions.find_rule(np.kron, (2, 2))
>>> rule.results
(('a0*b0', 'a1*b1'),)

```

The sizes are named by position: the first operand's axes are `a0`, `a1`, ..., the second's `b0`, `b1`, .... An operand that is an integer and not an array, such as the `n` of `np.triu_indices(n)`, has the rank `None` and one name, `a`:

```python
>>> functions.find_rule(np.triu_indices, (None,), dtypes=()).results
(('(a*a+a)//2',), ('(a*a+a)//2',))
>>> functions.find_rule(np.fft.rfft, (2,)).results
(('a0', 'a1//2+1'),)

```

The other arguments are held fixed, and given as `settings`. The operands are arrays of zeros, of `float64` unless `dtypes` says otherwise, one type per array operand: positions, as for `np.take`, want an integer type.

```python
>>> take = functions.find_rule(np.take, (2, 1), settings={"axis": 0}, dtypes=("float64", "intp"))
>>> take.results, take.raises
((('b0', 'a1'),), (('0*+', 'IndexError'),))

```

What the rule says about where the function raises is in two fields. `same` holds the sizes that must be equal, with the exception the function raises when they are not, as the inner sizes of a matrix product. `raises` holds patterns, one character per name: `0` for a size of 0, `1` for 1, `2` for 2 or more, `+` for 1 or more and `*` for any. `np.take` above raises `IndexError` where `a0` is 0 and `b0` is at least 1: a position taken from an empty axis.

```python
>>> functions.find_rule(np.matmul, (2, 2)).same
(('b0', 'a1', 'ValueError'),)

```

### What the search holds

1. Every mix of the sizes 0 to 3. Two sizes equal wherever the function returns are taken to be required equal.
2. Every mix of the sizes 0 to 11, or 4096 of them drawn at random when there are more than three sizes left. Each axis is fitted with a sum of these terms, with fractions for coefficients: 1, each size, each product of two sizes, and $\lfloor (x + r)/q \rfloor$ for each size $x$, $q$ 2 or 3 and $0 \le r < q$. A formula with fractions is written as one division: `n*n/2 + n/2` is `(n*n+n)//2`. Where the function raises is described by which sizes are 0, 1, or 2 and more.
3. The rule is then held to the function at 48 mixes of sizes up to 20, each with a size above 11.

Where any of that fails, `find_rule` raises `RuleNotFound` and says why. The larger and the smaller of two sizes are not in the search, so a function that needs them has no rule:

```python
>>> functions.find_rule(np.convolve, (1, 1), settings={"mode": "same"})
Traceback (most recent call last):
    ...
shaperules.functions.RuleNotFound: no formula fits axis 0 of result 0: none of degree 2 at most, with floored divisions by 2 and 3

```

A formula that fits every size probed and fails above them is not returned. `a[:12]` has length `n` on every size the fit sees:

```python
>>> functions.find_rule(lambda a: a[:12], (1,))
Traceback (most recent call last):
    ...
shaperules.functions.RuleNotFound: the rule found, (a0,), fails at sizes it was held to: at a0=13 it says the call returns (13,), and the call returns (12,)

```

A function is called a few thousand times, on arrays of up to a few thousand elements: well under a second for the functions on this page. At most six sizes are taken.

## Registering a rule

[`register(name, rule)`][shaperules.functions.register] makes [`function_shape`][shaperules.functions.function_shape] answer for a name. The name is dotted, as for `register_ufunc`, and a name holds one rule for each mix of ranks and settings.

```python
>>> def pairs(a, b):
...     return np.stack(np.meshgrid(a, b), axis=-1)

>>> functions.register("mylib.pairs", functions.find_rule(pairs, (1, 1)))
>>> answer = sr.function_shape("mylib.pairs", ("n",), ("m",))
>>> answer.reason
'mylib.pairs: a rule found by calling the function on small sizes, not a proof'
>>> sr.fmt_shape(answer.likely.value)
'(m, n, 2)'

```

`function_shape` takes the operands' shapes, and a size for an integer operand, and the settings, which must be those the rule was found with; `nan` is the same setting as `nan`. Where the sizes may fall where the function raised, the reason says so. Where they surely do, the likely reading is a `Refused` of kind `found`:

```python
>>> sr.function_shape("numpy.take", ("n", "m"), ("k",), settings={"axis": 0}).reason
'numpy.take: a rule found by calling the function on small sizes, not a proof; it raises IndexError where n == 0 and k >= 1'
>>> print(sr.function_shape("numpy.append", ("n", 3), ("k", 4), settings={"axis": 0}).likely.refusal)
numpy.append: 4 and 3 must be equal

```

A [`FoundRule`][shaperules.functions.FoundRule] holds only strings, integers and the settings. A client that finds a rule once can store its `repr`, and build it again and register it where NumPy is not installed:

```python
>>> rule
FoundRule(ranks=(2, 2), results=(('a0*b0', 'a1*b1'),), many=False, settings=(), same=(), raises=())
>>> functions.unregister("mylib.pairs")

```

## The rules shipped

The package ships rules found for five NumPy functions that have no hand-written rule. `tools/find_rules.py` writes them, and a test finds each again on the NumPy under test.

| Name | Operands | Settings | Result |
|---|---|---|---|
| `numpy.kron` | `(n, m)`, `(k, j)` | | `(n*k, m*j)` |
| `numpy.take` | `(n, m)`, `(k,)` positions | `axis=0` | `(k, m)`, `IndexError` where `n` is 0 and `k` is not |
| `numpy.meshgrid` | `(n,)`, `(m,)` | | two arrays of `(m, n)` |
| `numpy.append` | `(n, m)`, `(k, m)` | `axis=0` | `(n + k, m)`, `ValueError` where the second sizes differ |
| `numpy.convolve` | `(n,)`, `(m,)` | | `(n + m - 1,)`, `ValueError` where either is 0 |

```python
>>> functions.function_names()
('numpy.append', 'numpy.convolve', 'numpy.kron', 'numpy.meshgrid', 'numpy.take')
>>> sr.fmt_shape(sr.function_shape("numpy.kron", ("n", 2), (3, "m")).likely.value)
'(3*n, 2*m)'

```

A rule found for other ranks or settings is registered beside them under the same name, and one registered for the same ranks and settings takes the place of the shipped one.

## What a found rule means

A `Known` everywhere else in the library is a proof for every value the names can take. A found rule is the opposite kind of claim: the function gave these shapes at a few thousand sizes, and a formula of the kinds above fits all of them. That is why its answer is `Unknown`. The limits:

- The values are zeros. A function whose shape depends on the values, such as `np.unique` or `np.nonzero`, has a rule for zeros only, or none.
- The search holds polynomials of degree 2 and divisions of one size by 2 or 3. `max`, `min`, larger divisors and higher degrees are not found.
- Where the function raises is told only by which sizes are 0, 1, or more, and which must be equal. A function that raises where one size is larger than another has no rule.
- The rule is for the ranks and the settings it was found with. An axis as a parameter, and a run of leading axes, are not found yet.
- Element types are not found: `ufunc_table` asks a ufunc, and nothing asks another function yet.

## Next

- [Shape rules](shape-rules.md): the rules written by hand, whose `Known` is a proof.
- [Element types](dtypes.md#ufuncs-outside-numpy): `ufunc_table` and `register_ufunc`, the same idea for the element type of a ufunc from another library.
- [API reference](../reference/api.md#other-functions): `find_rule`, `register`, `function_shape` and `FoundRule`.
