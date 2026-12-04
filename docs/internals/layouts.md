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

## Next

In order of what a client planning loops needs:

1. **Overlap.** Whether two layouts over one buffer can share an element.
   `Known(False)` lets a write go straight into its target, as in
   `u[1:-1] = u[:-2] + u[2:]`. For two strided views it is a question about
   integer points in two boxes, which is decidable for integers and, for
   formulas, provable in the common cases (disjoint ranges of offsets, or one
   stride pattern interleaving another).
2. **The layout of an element-wise result** (`order="K"`): NumPy keeps the
   order of the operands' axes by their strides. It needs the operands'
   layouts and the broadcast shape, both of which are here.
3. **Reshape in Fortran order** and `np.ravel(a, order="K")`.
4. **Advanced indexing.** It copies, so its result is a new C-order buffer;
   the question worth a rule is whether NumPy keeps the order of the
   operand's axes in that copy.
