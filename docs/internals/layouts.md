# Layouts: design

This page records how the layout rules are built and why, and what comes
after them. How to use them is in the guide, under [Layouts](../guide/layouts.md).

## What a layout is

A layout is a shape, a stride per axis and an offset, so the element at
index `i` lies at `offset + sum(i[k] * strides[k])` in a buffer. That is
what NumPy keeps for every array (`shape`, `strides`, and the data pointer
less the start of the buffer), and the calls that make views change only
these three.

**Strides count elements.** No rule for indexing, moving axes or reshaping
depends on the item size, and contiguity and overlap can be worked out in
elements. A client that needs bytes multiplies by the item size. Strides in
bytes would be needed only for `.view()` with another element type, or for
buffers not aligned to their item size. A client that has either can wrap
these rules.

**Strides and offsets are sizes**, so they can be formulas over names, with
the same algebra as the shape rules: `n`, `4*n - 2`, `(n + 1)//2`. A stride
can be negative, after a slice with a negative step.

## What a layout claims

A layout claims where each element of the array lies, and nothing more:

- the stride of an axis of length 1 is never used to find an element;
- an array with no elements has no element to find, so neither its strides
  nor its offset mean anything.

NumPy itself gives these values that depend on how the array was made. An
empty `(2, 0, 3)` array of 8-byte elements has strides `(0, 0, 0)` from
`np.zeros`, and `(24, 24, 8)` from `np.arange(0).reshape(2, 0, 3)`.
`flags.c_contiguous` ignores them the same way. Leaving them
out makes more answers `Known`: the layout of `a[0:0]` holds whatever its
offset is said to be.

The tests hold exactly these claims to NumPy. For each assignment of small
sizes they build `np.arange(size).reshape(shape)`, make the chain of calls,
and compare the data pointer and the strides of the axes longer than 1.
They also check `.base`, which tells a view of that buffer from a copy.

## Known only where proven

As everywhere in the library, an answer is `Known` only when it holds for
every assignment of the names. With a plain name `n`, many answers depend on
whether `n` is 0 or 1: the stride of an axis of length 1 does not count, and
an empty array is contiguous. Those answers are `Unknown`, with the usual
reading (every name at least 2) as `likely`. [Facts](../guide/facts.md) turn
them into proofs, and every layout rule takes `facts=`.

## The rules and how they are made

**Axis movers.** `transpose`, `swapaxes`, `moveaxis` and `expand_dims` ask the
shape rule about a shape of distinct sizes above 1, and read from its answer
where each axis went. Their refusals are the shape rules' own, and their
permutations cannot drift from them.

**Indexing.** `index` takes its shape, and its verdict, from the shape rule.
It adds to the offset the position of the first element each item selects:
the integer, or the first element of the slice. A slice's first element is
`start` when the slice selects anything; a negative start counts from the
end, and is clamped to 0 when the axis is shorter. Where that depends on a
size, the answer is `Unknown`.

**Contiguity** is NumPy's test, last axis first: empty, or each axis longer
than 1 has the running product of the sizes after it as its stride. Each
axis's condition is decided with the size checks of `shaperules.dims`. A
condition that fails for every assignment gives `False` only when the array
is proven to have an element.

**Reshape** follows NumPy's `_attempt_nocopy_reshape` for C order:

1. An array with no elements, or one proven C-contiguous, gives a view in C
   order. NumPy does not call the procedure for those.
2. The axes of length 1 are dropped. An axis that may be 1 leaves the answer
   `Unknown`, since it would change the groups.
3. Old and new axes are matched in groups with equal products of sizes. With
   formulas, one product is proven smaller than another when the other is it
   times a quotient proven to be at least 2.
4. The old axes of each group must lie as in C order: each stride is the
   next size times the next stride. If one provably does not, the result is
   a copy.
5. The new axes of the group take the last old stride, multiplied up.

A copy is laid out in C order in a new buffer, at offset 0.

## Overlap

`overlap(a, b)` is `np.shares_memory` for two layouts. A layout does not
say which buffer it is over, so the rule takes the caller's word that the
two are over one. Whether two arrays share an element is the general
question: the integer points of two boxes, each mapped into the buffer by
its strides, and whether the images meet. NumPy's `solve_may_share_memory`
answers it for integers with a bounded search, and it is hard even there.
For formulas the rule has two proofs of `Known(False)`, which are sound and
cover the cases a client fusing loops meets first, and one of `Known(True)`.

**The ranges are apart.** A layout with an element reaches the offsets from
its first offset plus `(n_k - 1) * s_k` over its negative strides to its
first offset plus the same over its positive ones. When the least offset of
one is past the greatest of the other for every assignment, they share
nothing: `u[:3]` and `u[3:]`, or `a[0]` and `a[-1]`. The sign of each
stride must be proven, and axes of length 1 are skipped.

**A divisor separates the first offsets.** Every offset a layout reaches is
its first offset plus a multiple of each of its strides, so plus a multiple
of any divisor common to all the strides of both layouts. When the
difference of the first offsets is never a multiple of that divisor, they
never meet: `u[::2]` and `u[1::2]`. The divisor is one of two kinds:

- an integer: the greatest common divisor of every coefficient of every
  stride. The difference is then its constant term modulo what also
  divides its other terms;
- a formula: a stride that divides every other one. The difference is
  written as a multiple of it plus a remainder, and the remainder must be
  proven strictly between 0 and the divisor. The columns `a[:, 0]` and
  `a[:, 1]` of an `(n, m)` array have stride `m` and offsets 1 apart.

An array with no elements shares nothing, so neither proof needs a fact
that the arrays have elements: where a size is 0, `False` holds anyway.

**An element in both** proves `Known(True)`. The candidates are the first
element of each layout. Its distance from the other layout's first element
is split into an index of the other greedily, from the largest stride down:
each axis takes the multiple of its stride left of the distance, and none
must be left over. Then each part of the index must be proven in bounds,
and the first layout proven to have an element. This finds the neighbours
of a stencil, `u[1:-1]` against `u[:-2]` or `a[1:-1, 1:-1]` against
`a[2:, 2:]` one step down each axis, and a view and itself.

Anything else is `Unknown`, with `True` as the likely reading. That breaks
the rule that `likely` is the answer when no name is small: the proofs miss
pairs that are apart however large the sizes. `True` is the safe reading
for a client deciding whether to copy, and the reason names the element,
and the conditions, that would make it a proof.

**Bounds of a difference.** The difference of two offsets often has terms
of both signs. The first and the last row of an `(n, m)` array are
`m*n - 2*m + 1` apart, and `bounds` finds no least value for it: it adds
up the least value of each term, and `-2*m` has none. So the proofs also
write each name as its least size under the facts plus a new name, which
for `n >= 2` gives `m*q + 1`, and read the least value from that. A formula
with a floored division in it is left to `bounds`. This step is local to
the overlap rule for now; `Facts.bounds` could take it, which would prove
more for every rule.

The tests draw a base shape and two chains of views, ask the rules, and
compare every `Known` with `np.shares_memory` on real arrays, for every
assignment of small sizes the facts allow: in general, for known sizes,
and on axes long enough that every slice of a few elements has a layout.

### What the proofs miss

Checked against NumPy on random pairs of picks from one array, the pairs
that are apart and still `Unknown` are of these kinds:

- **Rows of a larger array that interleave.** Every other row of an
  `(n, m)` array against the rows between, `a[::2]` and `a[1::2]`: the
  strides `2*m` and 1 have no common divisor above 1, and the ranges
  overlap. The same holds for column blocks, `a[:, :2]` and `a[:, 2:]`,
  for every other column, `a[:, ::2]` and `a[:, 1::2]`, and for one row
  against every other row.
- **A shared element that is the first of neither view.** `u[1::2]` and
  `u[::3]` meet at offset 3, but neither first element is in the other, so
  the answer is `Unknown` where NumPy says `True`.
- **Symbolic slice bounds.** `u[:k]` and `u[k:]` are apart for every `k`,
  but `index` takes integer bounds only. That belongs with slices of
  formulas, not here.
- **Floored divisions.** A difference with a division in it is bounded by
  `bounds` alone, which knows that `(n+1)//2` is at least 0 and not that
  twice it is at most `n + 1`.

## Next

In order of what a client planning loops needs:

1. **The order of a loop in place.** Given a target and an operand that do
   overlap, whether a loop in C order over the target reads an element
   after it has written it. `u[:-1] = u[1:] + 1` is safe going forward and
   `u[1:] = u[:-1] + 1` is not. This is the dependence test of a loop
   compiler, and it follows `overlap`.
2. **Rows of a larger array**, the misses above. A third proof for overlap
   would split each address into a row, of a length that divides the outer
   strides of both layouts, and a place within the row. When the inner
   axes of each layout stay within one row, two layouts share an element
   only if they share a row and a place in it, and each of those is a
   smaller question of the same kind for the same proofs.
3. **The layout of an element-wise result** (`order="K"`): NumPy keeps the
   order of the operands' axes by their strides. It needs the operands'
   layouts and the broadcast shape, both of which are here.
4. **Reshape in Fortran order** and `np.ravel(a, order="K")`.
5. **Advanced indexing.** It copies, so its result is a new C-order buffer;
   the question worth a rule is whether NumPy keeps the order of the
   operand's axes in that copy.
