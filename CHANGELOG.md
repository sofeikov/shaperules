# Changelog

All notable changes to shaperules are recorded in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.2.0 (2026-12-01)

### Added

- `reduce_shape(name, shape, axis, keepdims)`: the shape of a reduction by
  its NumPy name, for 25 reductions. It knows what each one refuses, so the
  caller passes no flags: `max`, `min`, `ptp` and their `nan` forms need an
  element; `mean`, `std`, `var`, `median`, `nanmedian` and `average` refuse
  `axis=0` for an array with no axes; `argmax` and `argmin` take one axis;
  `average` raises `ZeroDivisionError` for a result with no elements.
  `reduce_shape_names()` lists the names. Each name is held against its own
  NumPy function, for a float array and an integer one.
- `Refusal.axis`: the axis at fault, for the refusals about one axis
  (`axis-out-of-range`, `axis-repeated`, `squeeze-size`). A caller that
  writes its own message reads it there.
- The refusal kind `average-empty`, raising `ZeroDivisionError`.

## 0.1.1 (2026-12-01)

### Changed

- The package description, the line PyPI shows under the name, says what the
  library does. No code changed.

## 0.1.0 (2026-12-01)

The first version. The rules were extracted from
[numty](https://github.com/sofeikov/numty).

### Added

- Sizes: plain integers, formulas over names, and `ANY` for a size nothing is
  known about. Formulas are kept in one of three canonical forms, `LinForm`,
  `DivForm` and `MonoForm`.
- `dim`, `shape`, `as_shape`, `sym`, `fresh`, `parse`, `fmt`, `fmt_shape`,
  `is_known`, `substitute` and `substitute_shape`, and the arithmetic and
  comparisons of `shaperules.dims`.
- The three answers `Known`, `Refused` and `Unknown`, with `unwrap` and
  `best`. A `Refusal` has a stable `kind`, a `message` and the name of the
  exception NumPy raises. `unwrap` raises `ShapeRefused` or `ShapeUnknown`.
- Shape rules: `broadcast`, `broadcast_pair`, `match_pair`, `matmul`,
  `reduce` (with `needs_elements=True` for `max`, `min` and `ptp`, and
  `scalar_axis=False` for `mean`, `std`, `var`, `median` and `average`),
  `arg_reduce`, `cumulative`, `transpose`, `swapaxes`, `moveaxis`, `squeeze`,
  `expand_dims`, `reshape` (with `-1`), `concatenate`, `stack`, `index` for
  basic indexing, and `slice_length`.
- The axis helpers `normalize_axis` and `normalize_axes`.
- Element types: `result_type`, with Python `int`, `float` and `complex` as
  NEP 50 weak scalars, `can_cast`, `ufunc_dtype` and `ufunc_dtypes` for every
  element-wise NumPy ufunc of one or two inputs, and `reduce_dtype` for
  sixteen reductions. Fourteen element types are covered, `bool` to
  `complex128`.
- Tables of ufunc and reduction result types, generated from NumPy by
  `tools/generate_tables.py`. They describe NumPy 2.1 and later.
- Tests that hold every shape rule against real NumPy calls for every
  assignment of small sizes to the names, and compare every element-type
  answer with NumPy.
- Documentation at <https://sofeikov.github.io/shaperules/>, with every
  example run by the test suite.

### Not in this version

- A Python integer that does not fit the array's type, which raises
  `OverflowError` in NumPy.
- Shapes of unknown rank.
- Indexing by arrays or masks.
- `einsum`, `numpy.linalg`, `numpy.fft` and the array constructors.
- Sums of products in the formula algebra: `n*m + 1` is `ANY`.
