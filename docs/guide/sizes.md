# Sizes

A size is the length of one axis of an array. A shape is a tuple of sizes, one per axis. In shaperules a size is one of three things:

- an `int`, when it is known;
- a formula over names, such as `n`, `2*n+1`, `(n+1)//2` or `h*w`;
- `ANY`, when nothing is known about it.

This page covers how to write each, what the rules can prove about them, and the arithmetic and comparisons a client can use on its own.

```python
>>> import shaperules as sr

```

## Writing sizes

Every rule accepts a size as an integer, as a string holding a formula, or as a size object built earlier. `dim` reads one size and `shape` reads several:

```python
>>> sr.dim(3)
3
>>> sr.fmt(sr.dim("2*n + 1"))
'2*n+1'
>>> sr.fmt_shape(sr.shape("batch", "2*n + 1", 3))
'(batch, 2*n+1, 3)'

```

A whole shape can be one string. `as_shape` reads it, and so does every rule:

```python
>>> sr.fmt_shape(sr.as_shape("batch, n, 3"))
'(batch, n, 3)'
>>> sr.fmt_shape(sr.matmul("batch, n, 64", "64, 10").value)
'(batch, n, 10)'

```

You rarely need `dim`, `shape` or `as_shape` yourself, since the rules call them on their arguments. They are useful for building a shape once and for comparing answers.

A size is never negative, and a `bool` is not a size:

```python
>>> sr.dim(-1)
Traceback (most recent call last):
    ...
ValueError: a size is not negative: -1

>>> sr.dim(True)
Traceback (most recent call last):
    ...
TypeError: a size is an integer, a formula or ANY, not a bool

```

## Names

A name stands for one non-negative integer, the same one wherever the name appears. Two consequences follow, and the rules rely on both:

- `n` equals `n`, in one shape or across shapes.
- `n + 1` never equals `n`.

Zero is a legal value. NumPy allows an axis of length 0, so a rule that claims something for every `n` has to be right at `n = 0` too. This is why taking `a[0]` from an axis of size `n` is not a proven success.

A name is a valid Python identifier that is not a Python keyword, and it can be dotted: `pkg.mod.N` is one name. `sym`, `Run` and the label of `fresh` enforce this directly—names such as `"if"`, `"3"`, `"a+b"` or `"k#1"` raise `ValueError`—so every name round-trips through `parse` and prints as valid Python:

```python
>>> sr.sym("n") == sr.dim("n")
True

```

A name is read as Python reads one, in Unicode's NFKC form, wherever it is given: in a formula, to `sym`, in facts and as a key of `substitute`. A run's name is read so too, so `*µ` and `*μ` are one run. So the micro sign `µ` and the Greek letter `μ` are one name:

```python
>>> sr.sym("\u00b5") == sr.dim("\u03bc")
True

```

## Formulas

`parse` reads a formula. A formula is built from integers, names, `+`, `-`, `*`, `//` by a positive integer, and parentheses. `dim` calls `parse` on a string, so the two read the same text.

```python
>>> sr.fmt(sr.parse("1 + n*2"))
'2*n+1'
>>> sr.fmt(sr.parse("(n + 1) // 2"))
'(n+1)//2'
>>> sr.fmt(sr.parse("w * h * 2"))
'2*h*w'

```

Formulas are kept in a canonical form: a fixed way of writing a formula, so that the order you wrote it in does not matter. Two sizes that have the same canonical form compare equal with `==`.

```python
>>> sr.dim("n + m") == sr.dim("m + n")
True
>>> sr.dim("2 * (n + 1)") == sr.dim("2*n + 2")
True
>>> sr.dim("n - n")
0
>>> sr.fmt(sr.dim("4*n // 2"))
'2*n'

```

A formula with no names left is a plain `int`.

Every formula is one kind of value, a `PolyForm`: a polynomial with integer coefficients. Its variables are atoms, and an atom is a name, or a formula divided by an integer and rounded down (a `Floor`). Products are multiplied out and like terms collected:

```python
>>> type(sr.dim("2*n + 1")).__name__
'PolyForm'
>>> sr.fmt(sr.dim("(n + 1) * m"))
'm*n+m'
>>> sr.fmt(sr.dim("(h + 2) * (w + 2)"))
'h*w+2*h+2*w+4'
>>> sr.fmt(sr.dim("n//2 * 3"))
'3*(n//2)'

```

Terms print highest degree first, then in the order of their names, the constant last.

For `+`, `-` and `*` the one spelling is complete: two formulas that are equal for every assignment of their names are the same polynomial, and so compare equal.

```python
>>> sr.dim("(n + k) * m") == sr.dim("m*n + k*m")
True

```

A division is brought to one spelling as far as the arithmetic can take it. What divides exactly leaves the division, a factor shared by the divisor and every coefficient left cancels, and a division of a division is one division:

```python
>>> sr.fmt(sr.dim("(n - 1) // 2"))
'(n+1)//2-1'
>>> sr.fmt(sr.dim("(n // 2 + 1) // 3"))
'(n+2)//6'

```

A division whose dividend is one other division, a multiple of that division's own dividend and a constant is folded too, where it comes to one formula at every size: `(n + n//2) // 3` is `n//2`, since `n` is `2*(n//2)` plus 0 or 1.

```python
>>> sr.fmt(sr.dim("(n + n//2) // 3"))
'n//2'

```

Beyond that a division is an atom, and the algebra does not look inside it. `n//2 + (n + 1)//2` is `n` for every `n`, and does not compare equal to `n`. A rule then answers `Unknown` where it could have answered `Known`; it never answers wrongly.

### Formulas too large to keep

Multiplying out can make many terms. A formula past any of the algebra limits—more than `64` terms (`forms.MAX_TERMS`), a division nested more than `16` deep (`forms.MAX_DEPTH`), more than `256` names and divisions written out (`forms.MAX_ATOMS`), polynomial degree above `16` (`forms.MAX_DEGREE`), or any coefficient or floor divisor wider than `256` bits (`forms.MAX_COEFF_BITS`)—is read as `ANY`. No formula is ever approximated.

```python
>>> sr.dim("(a + 1)*(b + 1)*(c + 1)*(d + 1)*(e + 1)*(f + 1)*(g + 1)")
ANY

```

Text that is not a formula at all is an error:

```python
>>> sr.dim("n / 2")
Traceback (most recent call last):
    ...
ValueError: not a size formula: 'n / 2'

>>> sr.dim("n // m")
Traceback (most recent call last):
    ...
ValueError: a size is divided by a positive integer only: 'n // m'

```

## ANY

`ANY` is the size nothing is known about. Write it as `sr.ANY` or as `"?"` in a string.

```python
>>> sr.dim("?") is sr.ANY
True
>>> sr.fmt_shape(sr.shape("batch", "?", 3))
'(batch, ?, 3)'

```

A name is known to equal itself. `ANY` is not: two `ANY` sizes may be different sizes. So a rule proves less about `ANY` than about a name.

```python
>>> sr.broadcast(("n",), ("n",)) == sr.Known(sr.shape("n"))
True
>>> sr.broadcast(("?",), ("?",)).reason
'sizes at axis -1 must be equal or 1: ? and ?'

```

`ANY` in a `Known` answer means that axis exists and its size is not known:

```python
>>> sr.fmt_shape(sr.matmul(("?", "n"), ("n", 5)).value)
'(?, 5)'

```

## Fresh names

`fresh` returns a named size that no other call returns. Use it for a length that is fixed but not known yet, such as the number of elements a boolean mask selects. It equals itself, and it is not known to equal anything else. That is more than `ANY` gives you.

```python
>>> selected = sr.fresh("selected")
>>> other = sr.fresh("selected")
>>> selected == other
False
>>> sr.broadcast((selected, 3), (selected, 1)) == sr.Known((selected, 3))
True

```

The names are numbered in the order they are made, `selected#1`, `selected#2` and so on, counting from the start of the process. `fmt` prints such a name, but `parse` refuses that text, because `#` is not part of a formula: Python would read the rest as a comment. A printed condition writes such a name between backticks, `` `selected#1` == 3 ``, for the same reason ([Writing a guard](answers.md#writing-a-guard)).

### Fresh names in several processes

Every process counts from 1, so two processes each make a `selected#1`, for lengths that have nothing to do with each other. A pickle keeps them apart: it writes a fresh name with a tag of the process that made it. This holds for sizes and shapes, for answers, `Facts`, conditions, layouts and every other object of the library that you send to a worker process or keep in a cache on disk.

- In the process that made it, the name is `selected#1`. It comes back from a worker or a cache as the same name.
- In another process, the name is `selected#1.` and the tag, 16 hex digits. It is a name like any other there, not known to equal the `selected#1` of that process. Messages print it in full, and its full text is a key for `substitute` and a name for `Facts`, as `dims.names` gives it.
- The child of a fork has the names made before the fork, and they are the same names in the parent and in the child. A name made after the fork belongs to the process that made it.

```python
>>> import pickle, subprocess, sys
>>> code = "import pickle, sys, shaperules as sr; sys.stdout.buffer.write(pickle.dumps(sr.Mask(('m',), sr.fresh('rows'))))"
>>> theirs = pickle.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, check=True).stdout)
>>> sr.fmt(theirs.length, lambda name: name.split(".")[0])
'rows#1'
>>> type(sr.broadcast((sr.fresh("rows"),), (theirs.length,))).__name__
'Unknown'
>>> pickle.loads(pickle.dumps(selected)) == selected
True

```

Only a pickle carries the tag:

- Text about a name that this process made does not: the `repr` of a size, the reason of an answer, the message of a refusal, and a name sent as plain text, such as those of `dims.names`, `Condition.pins` or the keys of `Bindings.dims`. Send the size, the condition or the `Bindings` itself.
- A pickle stored by 0.21.3 or an earlier version has no tag, and its `selected#1` is read as this process's own. Delete such a cache.

What the rules know about each kind of size:

| Size | Equals itself | Equals another size |
|---|---|---|
| An integer, `3` | Yes | Decided by its value. |
| A name, `"n"` | Yes | Proven where the formulas say so: `n` is `n`, and never `n + 1`. Not known for another name. |
| A fresh name, `fresh("k")` | Yes | As a name, and no other call returns the same one, in this process or another. |
| `ANY`, `"?"` | Not known | Not known. |

## Arithmetic

The arithmetic on sizes lives in `shaperules.dims`. Each function accepts what `dim` accepts and returns a size in canonical form. The result is `ANY` when an operand is `ANY`, or when it would be too large to keep, as above.

```python
>>> from shaperules import dims

>>> sr.fmt(dims.add("n", "n + 1"))
'2*n+1'
>>> sr.fmt(dims.sub("n", 1))
'n-1'
>>> sr.fmt(dims.mul("h", "w"))
'h*w'
>>> sr.fmt(dims.mul(2, "n + 1"))
'2*n+2'
>>> sr.fmt(dims.mul("n + 1", "m"))
'm*n+m'
>>> sr.fmt(dims.floordiv("n + 1", 2))
'(n+1)//2'

```

`prod` multiplies the sizes of a shape, which gives its number of elements:

```python
>>> sr.fmt(dims.prod(sr.shape("b", "c", "h", "w")))
'b*c*h*w'

```

`exact_div` divides when the quotient is a formula, and returns `None` when no such formula was found. The divisor may be a sum. `reshape` uses it to work out a `-1`.

```python
>>> sr.fmt(dims.exact_div("b*c*h*w", "b"))
'c*h*w'
>>> sr.fmt(dims.exact_div("n*m + n + m + 1", "n + 1"))
'm+1'
>>> dims.exact_div("n + 1", 2) is None
True

```

A size object has no operators of its own: a formula is a tuple of terms, and Python's operators would act on the tuple. `+`, `*`, `<` and the rest raise `TypeError`, and `==` compares two sizes. The same holds beside a NumPy integer, on either side:

```python
>>> sr.sym("n") * 2
Traceback (most recent call last):
    ...
TypeError: a size has no operators: its arithmetic is shaperules.dims.add, sub, mul, floordiv and prod, or a formula as text, as dim('2*n + 1')

>>> import numpy as np
>>> sr.sym("n") == np.int64(3), sr.sym("n") in [np.int64(3)]
(False, False)

```

Two details are worth knowing:

- `sub` returns a formula, and a formula can go below zero. `n-1` is -1 when `n` is 0. A rule that subtracts checks the bounds itself.
- A product with a known 0 is 0, whatever the other size is, `ANY` included.

## Comparing sizes

The comparisons in `shaperules.dims` are proofs, like the answers of the rules. `True` means the statement holds for every assignment of the names. `False` means it was not proven. It does not mean the opposite holds.

| Function | True when |
|---|---|
| `equal(a, b)` | The two sizes are equal for every assignment. |
| `unequal(a, b)` | The two sizes differ for every assignment. |
| `can_be(a, k)` | False only when the size provably never has the value `k`. |
| `at_least(a, k)` | The size is at least `k` for every assignment. |
| `at_most(a, k)` | The size is at most `k` for every assignment. |
| `never_negative(a)` | A difference of sizes, which may be negative, is at least 0 for every assignment. |
| `never_positive(a)` | A difference of sizes is at most 0 for every assignment. |

Each reads its sizes as `dim` does, so `dims.equal("n + m", "m + n")` is `True`. `bounds(a)` gives the least and greatest value the proofs find, either `None` where there is none.

```python
>>> n, m = sr.dim("n"), sr.dim("m")

>>> dims.equal(n, n), dims.equal(n, m)
(True, False)
>>> dims.unequal(n, sr.dim("n + 1")), dims.unequal(n, m)
(True, False)

```

`at_least(a, 0)` holds for every size, which is never negative. `never_negative` and `never_positive` read a difference of sizes, which may be: `n - n//2` is at least 0, with the division read at the end of its range the sign needs, `n - 1` is not known to be, and `ANY`, whose sign is not known, proves nothing:

```python
>>> dims.never_negative(dims.sub(n, "n//2")), dims.never_negative(dims.sub(n, 1)), dims.never_negative(sr.ANY)
(True, False, False)
>>> dims.bounds(dims.sub(n, "n//2"))
(0, None)

```

`n` and `m` are neither provably equal nor provably unequal, since they may or may not have the same value. The same goes for `2*n` and `n`, which are equal exactly when `n` is 0:

```python
>>> dims.equal(sr.dim("2*n"), n), dims.unequal(sr.dim("2*n"), n)
(False, False)

```

Two sizes are proven to differ when their difference is never 0: every term of it has one sign, and its constant is not 0. `(h + 2)*(w + 2)` and `h*w` differ by `2*h + 2*w + 4`:

```python
>>> dims.unequal(sr.dim("(h + 2)*(w + 2)"), sr.dim("h*w"))
True

```

The bounds come from the form itself. Every size is at least 0, `n + 2` is at least 2, and `2*n` is never 1:

```python
>>> dims.at_least(sr.dim("n + 2"), 2), dims.at_least(n, 1)
(True, False)
>>> dims.can_be(n, 1), dims.can_be(sr.dim("2*n"), 1)
(True, False)

```

`ANY` proves nothing: it is not known to equal or to differ from anything.

## Printing and reading back

`fmt` prints a size and `fmt_shape` prints a shape, the way NumPy prints one. For a formula over ordinary names, `parse` reads the text of `fmt` back to the same size. An ordinary name is what `parse` reads: Python identifiers that are not keywords, joined by dots. `sym` takes only those names, and `fresh` makes names no formula spells; `fmt` prints such a name, such as `k#1`, but `parse` does not read it back.

```python
>>> sr.fmt_shape(sr.shape("n"))
'(n,)'
>>> sr.fmt_shape(())
'()'
>>> size = sr.dim("(n + 1) // 2 + 3")
>>> sr.fmt(size)
'(n+1)//2+3'
>>> sr.parse(sr.fmt(size)) == size
True

```

Both take a `display` function that maps a name to the text shown for it. A client whose names are long can shorten them for a message:

```python
>>> long = sr.dim("pkg.mod.N + 1")
>>> sr.fmt(long)
'pkg.mod.N+1'
>>> sr.fmt(long, display=lambda name: name.rsplit(".", 1)[-1])
'N+1'

```

## Putting numbers in

`substitute` replaces names by integers. With every name given, the result is an `int`. With some given, it is a smaller formula. `substitute_shape` does the same for a whole shape.

```python
>>> sr.substitute(sr.dim("2*n + 1"), {"n": 4})
9
>>> sr.fmt(sr.substitute(sr.dim("n + m"), {"n": 4}))
'm+4'
>>> sr.substitute_shape(sr.shape("batch", "2*n + 1", 3), {"batch": 8, "n": 5})
(8, 11, 3)

```

Each value given is a non-negative scalar integer (a plain Python `int`, or a signed or small unsigned NumPy integer scalar): a float, a `bool`, a `np.bool_`, an `IntEnum`, a `np.uint64`, a NumPy array or an `__index__` object raises `TypeError`, and a negative integer raises `ValueError`. `dim`, `as_shape`, `shape`, `IntArray` and `Mask` enforce the same exact types—shapes accept only a `tuple`, a `list`, a `str` or a `torch.Size`, never a `range`, `set`, generator, namedtuple or NumPy array. A name is given as text or as the size `sym` or `fresh` returned. Values that make a size negative are an error too, since no array has that size, and so are values that leave a formula negative whatever the other names are:

```python
>>> sr.substitute(sr.dim("n - 1"), {"n": 0})
Traceback (most recent call last):
    ...
ValueError: n-1 is negative for these sizes

>>> sr.substitute(sr.dim("c - a - 4"), {"c": 3})
Traceback (most recent call last):
    ...
ValueError: -a+c-4 is negative for these sizes, whatever the other names are

```

A client can use this to turn a symbolic answer into a concrete shape once the sizes are known, without asking the rule again.

## Looking inside

`is_known` says whether a size is a plain integer. `dims.names` lists the names a size or a shape mentions. Both read a size as `dim` does, so `"3"` is known and `dims.names("n + m")` is `('m', 'n')`.

```python
>>> sr.is_known(sr.dim(3)), sr.is_known(sr.dim("n")), sr.is_known(sr.ANY)
(True, False, False)
>>> dims.names(sr.shape("batch", "h*w", "2*n + 1"))
('batch', 'h', 'n', 'w')

```

The functions on this page are documented one by one in the [API reference](../reference/api.md#sizes).

## Next

- [The three answers](answers.md): what a rule says about sizes it cannot decide.
- [Facts about names](facts.md): tell the rules that a name is at least 1, at most 64, or equal to another.
- [Runs of axes](runs.md): a shape with any number of leading axes, `(*B, n, 3)`.
