"""Slices and the walk of a key: which axes each item takes, and of one slice its parts, step and length.

`placed` walks a key over the axes, for `indexing` and `layout` alike.
Of one slice over one axis: its parts, its step's sign, where each end
falls and how many elements it selects; `indexing` asks this module about
each slice, and `layout` where a slice starts. Python clamps a bound to
the axis as `slice.indices` does: a positive step clamps a start or a stop
to `[0, size]`, a negative one to `[-1, size - 1]`. `bound_at` is that
clamp over a size that is a formula, `_clamped` its cases, `_end` its
integer form.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from math import gcd, isqrt
from typing import TYPE_CHECKING, Any, cast

from . import forms
from ._cases import split
from ._context import ACTIVE, LIBRARY
from ._read import is_scalar_int
from .cases import FALSE, TRUE, Case, Cases, Condition, Split, all_of, compare
from .dims import (
    ANY,
    AnyDim,
    Dim,
    Sizes,
    add,
    at_least,
    bounds,
    can_be,
    equal,
    exact_div,
    floordiv,
    fmt,
    neg,
    never_negative,
    never_positive,
    normalize,
    sub,
    unequal,
)
from .facts import _form_divisor, _interval
from .forms import PolyForm
from .outcome import Known, Outcome, Refused, Unknown

if TYPE_CHECKING:
    from .facts import Facts


def one_axis(item: object) -> int:
    """How many axes of the array one basic item of a key takes: an integer or a slice one, `None` and `...` none."""
    return int(item is not None and item is not Ellipsis)


def placed(
    items: Sequence[Any], rank: int, takes: Callable[[Any], int] = one_axis
) -> list[tuple[Any, int, int]] | None:
    """Each item of a key with one `...` at most, the first axis it takes, and how many it takes.

    `...` stands for the axes the other items leave, and is put at the end
    of a key that has none. `takes` says how many axes an item other than
    `...` takes. None where the items take more axes than `rank`.
    """
    taken = sum(takes(item) for item in items if item is not Ellipsis)
    if taken > rank:
        return None
    walk: list[tuple[Any, int, int]] = []
    axis = 0
    for item in [*items, Ellipsis] if all(item is not Ellipsis for item in items) else items:
        count = rank - taken if item is Ellipsis else takes(item)
        walk.append((item, axis, count))
        axis += count
    return walk


def _resolve(value: Dim, facts: Facts | None) -> Dim:
    """Collapse `value` to an integer when `facts` pin its bounds."""
    if facts is None or isinstance(value, (int, AnyDim)):
        return value
    simplified = facts.simplify(value)
    if isinstance(simplified, int):
        return simplified
    low, high = bounds(value, facts)
    if low is not None and low == high:
        return low
    return value


def _cancel(value: Dim, facts: Facts | None) -> Dim:
    """Pick a simpler equivalent form of `value` under `facts` when equalities cancel terms."""
    if facts is None or not facts._fixed or not isinstance(value, PolyForm):
        return value
    allowed = set(forms.names(value))
    best: Dim = value
    best_terms = len(value.terms)
    best_local = True
    for (way,) in facts._ways(value):
        if isinstance(way, int):
            return way
        if isinstance(way, PolyForm):
            way = facts._prefer_names(way, allowed)
            if isinstance(way, int):
                return way
            if isinstance(way, PolyForm):
                is_local = set(forms.names(way)) <= allowed
                if len(way.terms) < best_terms or (len(way.terms) == best_terms and is_local and not best_local):
                    best = way
                    best_terms = len(way.terms)
                    best_local = is_local
    return best


def part(value: object) -> Dim | None:
    """A start, stop or step: an integer of either sign, a size such as `k` or `n - 1`, or None."""
    if value is None:
        return None
    if isinstance(value, (PolyForm, AnyDim)):
        return _resolve(normalize(value), ACTIVE.get())
    if is_scalar_int(value):
        return int(cast(Any, value))
    raise TypeError(f"slice indices must be integers, sizes or None, not {type(value).__name__}")


def step_sign(step: Dim | None) -> int | None:
    """The sign of a step as `part` reads it: 1, -1 or 0, or None where it is not proven.

    No step is a step of 1. A step that is a size has a sign where it is
    proven at least 1 or at most -1; one that may be 0, or of either sign,
    has none.
    """
    if step is None:
        return 1
    if isinstance(step, PolyForm):
        step = _resolve(step, ACTIVE.get())
    if isinstance(step, int):
        return (step > 0) - (step < 0)
    if isinstance(step, AnyDim):
        return None
    if at_least(step, 1):
        return 1
    if never_positive(add(step, 1)):
        return -1
    return None


def slice_count(size: int, item: slice) -> int:
    """How many elements `item` selects from an axis of `size`: `len(range(*item.indices(size)))`."""
    return len(range(*item.indices(size)))


def _floor_divisors(form: PolyForm) -> tuple[int, ...]:
    """Distinct divisors greater than 1 among the floored divisions inside `form`."""
    found: set[int] = set()

    def walk(f: PolyForm) -> None:
        for mono, _ in f.terms:
            for atom in mono:
                if isinstance(atom, forms.Floor):
                    if atom.div > 1:
                        found.add(atom.div)
                    walk(atom.inner)

    walk(form)
    return tuple(sorted(found))


def _int_root(n: int, d: int) -> int:
    """Exact integer `floor(n ** (1 / d))` for `n >= 0` and `d >= 1`."""
    if d <= 1 or n <= 1:
        return n
    if d == 2:
        return isqrt(n)
    r = max(1, int(round(n ** (1.0 / d))))
    while (r + 1) ** d <= n:
        r += 1
    while r > 0 and r ** d > n:
        r -= 1
    return r


def _align(value: int, name: str, facts: Facts | None, *, high: int | None = None) -> int:
    """Move `value` to a nearby integer satisfying `name`'s lower, upper, divisor and excluded facts."""
    if facts is None:
        return value
    low = facts._low.get(name, 0)
    step = facts._divisors.get(name, 1)
    excluded = facts._excluded.get(name, ())
    if high is not None and value > high:
        candidate = high - (high % step)
        while candidate >= low and candidate in excluded:
            candidate -= step
        return candidate if candidate >= low else low
    candidate = max(value, low)
    if step > 1 and candidate % step != 0:
        candidate += step - (candidate % step)
    while candidate in excluded:
        candidate += step
    if high is not None and candidate > high:
        candidate = high - (high % step)
        while candidate >= low and candidate in excluded:
            candidate -= step
        return candidate if candidate >= low else low
    return candidate


def _align_residues(
    value: int,
    name: str,
    facts: Facts | None,
    divs: tuple[int, ...],
    *,
    high: int | None = None,
) -> tuple[int, ...]:
    """One or two nearby valid values for `name` that exercise non-degenerate residues of `divs`."""
    if not divs:
        return (_align(value, name, facts, high=high),)
    low = 0 if facts is None else facts._low.get(name, 0)
    step = 1 if facts is None else facts._divisors.get(name, 1)
    excluded = frozenset() if facts is None else facts._excluded.get(name, frozenset())
    relevant = [d for d in divs if step % d != 0]
    if not relevant:
        return (_align(value, name, facts, high=high),)
    d_max = max(relevant)
    g = gcd(step, d_max)
    q = d_max // g
    if q == 2:
        targets = (0, g)
    elif q <= 4:
        targets = (g, 2 * g)
    else:
        targets = (2 * g, (q // 2 + 1) * g)
    other_divs = [d for d in relevant if d != d_max and d >= 3]
    out: list[int] = []
    for target_rem in targets:
        mod, rem = _combine_congruence(step, 0, d_max, target_rem)
        if high is not None:
            top = min(value, high)
            cand = top - (top - rem) % mod
            while cand >= low and cand in excluded:
                cand -= mod
            if other_divs and cand >= low:
                shifted = cand
                for _ in range(max(other_divs)):
                    if all(shifted % d != 0 for d in other_divs) and shifted not in excluded:
                        cand = shifted
                        break
                    shifted -= mod
                    if shifted < low:
                        break
            if cand < low:
                cand = low + (rem - low) % mod
                while cand <= high and cand in excluded:
                    cand += mod
                if cand > high:
                    continue
        else:
            bot = max(value, low)
            cand = bot + (rem - bot) % mod
            while cand in excluded:
                cand += mod
            if other_divs:
                shifted = cand
                for _ in range(max(other_divs)):
                    if all(shifted % d != 0 for d in other_divs) and shifted not in excluded:
                        cand = shifted
                        break
                    shifted += mod
        if cand not in out:
            out.append(cand)
    return tuple(out) if out else (_align(value, name, facts, high=high),)


def _probe_consistent(probe: dict[str, int], facts: Facts | None, sim_size: Dim) -> bool:
    """Whether `probe` keeps `sim_size >= 0` and can be extended to satisfy `facts`."""
    if isinstance(sim_size, PolyForm) and all(n in probe for n in forms.names(sim_size)):
        if forms.evaluate(sim_size, probe) < 0:
            return False
    if facts is None:
        return True
    extended = dict(probe)
    if facts._fixed:
        for who, val in facts._fixed.items():
            if who in extended:
                continue
            if isinstance(val, int):
                extended[who] = val
            elif all(n in extended for n in forms.names(val)):
                v = forms.evaluate(val, extended)
                if v < 0:
                    return False
                extended[who] = v
    if not facts.holds(extended):
        return False
    for who, bound in facts._within:
        if who not in extended:
            continue
        if isinstance(bound, int):
            if extended[who] > bound:
                return False
        elif isinstance(bound, PolyForm) and all(n in extended for n in forms.names(bound)):
            if extended[who] > forms.evaluate(bound, extended):
                return False
    if not facts._stated:
        return True
    rel_facts: list[tuple[str, str, Dim]] = []
    for who, rel, bound in facts._stated:
        if rel not in ("<=", "==", "!="):
            continue
        b_names = forms.names(bound) if isinstance(bound, PolyForm) else ()
        if who not in extended or any(n not in extended for n in b_names):
            rel_facts.append((who, rel, bound))
    if not rel_facts:
        return True
    reached = set(extended)
    while True:
        added = False
        for who, _, bound in rel_facts:
            b_names = forms.names(bound) if isinstance(bound, PolyForm) else ()
            if who in reached or any(n in reached for n in b_names):
                if who not in reached:
                    reached.add(who)
                    added = True
                for n in b_names:
                    if n not in reached:
                        reached.add(n)
                        added = True
        if not added:
            break
    active = [
        f
        for f in rel_facts
        if f[0] in reached and (not isinstance(f[2], PolyForm) or all(n in reached for n in forms.names(f[2])))
    ]
    if not active:
        return True
    lo: dict[str, int] = {n: extended[n] if n in extended else facts._low.get(n, 0) for n in reached}
    hi: dict[str, int] = {n: extended[n] for n in extended}
    for n in reached:
        if n not in hi and n in facts._high:
            hi[n] = facts._high[n]
    for _ in range(len(active) + 2):
        changed = False
        fixed_now = {n: lo[n] for n in reached if n in hi and lo[n] == hi[n]}
        for who, rel, bound in active:
            if rel == "!=":
                if isinstance(bound, int):
                    if who in fixed_now and fixed_now[who] == bound:
                        return False
                elif isinstance(bound, PolyForm) and (other := forms.as_name(bound)) is not None:
                    if who in fixed_now and other in fixed_now and fixed_now[who] == fixed_now[other]:
                        return False
                continue
            b_lo, b_hi, _ = _interval(bound, lo, hi)
            if rel == "<=":
                if b_hi is not None and (who not in hi or b_hi < hi[who]):
                    hi[who] = b_hi
                    changed = True
                if isinstance(bound, PolyForm):
                    sub_b = forms.substitute_bounded(bound, fixed_now) if fixed_now else bound
                    if isinstance(sub_b, PolyForm):
                        lin = forms.as_linear(sub_b)
                        target_lo = lo[who]
                        if lin is None and (relaxed := forms.relaxed(sub_b, upper=True)) is not None:
                            looser, times = relaxed
                            if isinstance(looser, PolyForm):
                                lin = forms.as_linear(looser)
                                target_lo = lo[who] * times
                        if lin is not None:
                            other, a, c = lin
                            if a > 0:
                                need = -((c - target_lo) // a)
                                if need > lo[other]:
                                    lo[other] = need
                                    changed = True
                            else:
                                most = (c - target_lo) // -a
                                if other not in hi or most < hi[other]:
                                    hi[other] = most
                                    changed = True
            elif rel == "==":
                if b_lo is not None and b_lo > lo[who]:
                    lo[who] = b_lo
                    changed = True
                if b_hi is not None and (who not in hi or b_hi < hi[who]):
                    hi[who] = b_hi
                    changed = True
                if who in fixed_now and isinstance(bound, PolyForm):
                    sub_b = forms.substitute_bounded(bound, fixed_now)
                    if isinstance(sub_b, PolyForm):
                        lin = forms.as_linear(sub_b)
                        if lin is not None:
                            other, a, c = lin
                            rem = fixed_now[who] - c
                            if rem % a != 0:
                                return False
                            val = rem // a
                            if val < lo[other] or (other in hi and val > hi[other]):
                                return False
                            if lo[other] != val or hi.get(other) != val:
                                lo[other] = hi[other] = val
                                changed = True
        for n in reached:
            step = facts._divisors.get(n, 1)
            excl = facts._excluded.get(n, ())
            if step > 1:
                if lo[n] % step != 0:
                    lo[n] += step - (lo[n] % step)
                    changed = True
                if n in hi and hi[n] % step != 0:
                    hi[n] -= hi[n] % step
                    changed = True
            if excl:
                while lo[n] in excl:
                    lo[n] += step
                    changed = True
                if n in hi:
                    while hi[n] in excl and hi[n] >= lo[n]:
                        hi[n] -= step
                        changed = True
            if n in hi and lo[n] > hi[n]:
                return False
        if not changed:
            break
    return True


def _positive_names(form: Dim) -> set[str]:
    """Names appearing in at least one positive-coefficient term of `form`."""
    if not isinstance(form, PolyForm):
        return set()
    pos: set[str] = set()
    for mono, c in form.terms:
        if c > 0:
            for atom in mono:
                if isinstance(atom, str):
                    pos.add(atom)
                else:
                    pos.update(forms.names(atom.inner))
    return pos if pos else set(forms.names(form))


def _joint_axis_target(form: PolyForm, limit: int) -> int:
    """Per-variable scale so the positive terms of `form` stay at or below `limit`."""
    pos_terms = [(mono, c) for mono, c in form.terms if c > 0 and mono]
    if not pos_terms:
        return max(1, limit)
    deg = min(max(len(mono) for mono, _ in pos_terms), 4)
    coeff_sum = sum(c for _, c in pos_terms)
    return max(1, _int_root(max(1, limit // max(1, coeff_sum)), deg))


def _long_axis_sign(value: Dim, size: Dim, *, zero_positive: bool = False) -> int | None:
    """The sign of `value` where the axis is long, or None when it is not settled.

    Returns 1 when `value` is positive on a long axis (or non-negative when
    `zero_positive=True`), -1 when it is at most 0 (or negative when
    `zero_positive=True`), and None when the probes disagree or cannot
    satisfy the active facts. Axis names sit far above products of other
    names when the axis is uncapped, or near their joint upper bound with
    non-axis names scaled below the evaluated axis size when the axis is
    finite or capped; distinct free names are probed asymmetrically so
    `k - m` does not cancel to 0, and floored divisions are probed off
    multiples of their divisors.
    """
    if isinstance(value, AnyDim):
        return None
    if isinstance(value, int):
        return 1 if (value >= 0 if zero_positive else value > 0) else -1
    if zero_positive:
        if never_negative(value):
            return 1
        if never_positive(add(value, 1)):
            return -1
    else:
        if never_positive(value):
            return -1
        if never_negative(value):
            return 1
    facts = ACTIVE.get()
    sim_size = size
    if facts is not None:
        simplified = facts.simplify(value)
        if isinstance(simplified, AnyDim):
            return None
        if isinstance(simplified, int):
            return 1 if (simplified >= 0 if zero_positive else simplified > 0) else -1
        value = simplified
        if isinstance(size, PolyForm):
            s_size = facts.simplify(size)
            if not isinstance(s_size, AnyDim):
                sim_size = s_size
    axis = set(forms.names(sim_size))
    axis_pos = _positive_names(sim_size)
    if isinstance(sim_size, int):
        size_high: int | None = sim_size
    else:
        _, raw_high = bounds(size, facts)
        _, sim_high = bounds(sim_size, facts)
        if raw_high is None:
            size_high = sim_high
        elif sim_high is None:
            size_high = raw_high
        else:
            size_high = min(raw_high, sim_high)
    max_const = max((abs(c) for _, c in value.terms), default=1)
    divs = _floor_divisors(value)
    max_div = max(divs, default=1)
    max_deg = min(max((len(mono) for mono, _ in value.terms), default=1), 4)
    axis_free: list[tuple[str, int]] = []
    axis_bounded: list[tuple[str, int, int]] = []
    other_free: list[tuple[str, int]] = []
    other_bounded: list[tuple[str, int, int]] = []
    for name in forms.names(value):
        low = 0 if facts is None else facts._low.get(name, 0)
        high = None if facts is None else facts._high.get(name)
        if name in axis:
            if high is not None:
                axis_bounded.append((name, low, high))
            elif size_high is None or name in axis_pos:
                axis_free.append((name, low))
            else:
                other_free.append((name, low))
        elif high is not None:
            other_bounded.append((name, low, high))
        else:
            other_free.append((name, low))
    other_quartiles: tuple[int, ...] = ()
    other_cross: int | None = None
    capped_axis_target: dict[str, int] = {}
    if size_high is None:
        const_scale = max_const * max_div
        boost = max(1 << 10, const_scale << 2)
        max_bounded_high = max((h for _, _, h in other_bounded), default=0)
        if not axis_free:
            max_bounded_high = max(max_bounded_high, max((h for _, _, h in axis_bounded), default=0))
        max_other_low = max((lo for _, lo in other_free), default=0)
        other_base = max(1 << 10, max_other_low, max_bounded_high << 10, const_scale << 10) + 3
        other_high = (other_base ** max_deg) * boost + 3
        other_peak = other_high if len(other_free) >= 2 else other_base
        max_axis_low = max((lo for _, lo in axis_free), default=0)
        axis_base = (
            max(
                1 << 60,
                max_axis_low,
                ((other_peak ** max_deg) * boost) if other_free else (other_base * boost),
            )
            + 3
        )
        axis_high = (axis_base ** max_deg) * boost + 3
    else:
        cap = size_high
        # Jointly size axis names when equalities or caps constrain a multi-name axis (e.g. `n == h*w, n <= 512`).
        joint_constraints: list[tuple[PolyForm, int]] = []
        if facts is not None and facts._fixed:
            for who, val in facts._fixed.items():
                who_high = facts._high.get(who)
                if who_high is not None and isinstance(val, PolyForm):
                    v_names = set(forms.names(val))
                    if v_names and v_names <= axis:
                        joint_constraints.append((val, who_high))
        if isinstance(sim_size, PolyForm):
            # Prefer a fixed-name cap over `sim_size` when `sim_size` is a derived expression like `h*w - (h*w)//2`.
            if not any(set(forms.names(f)) == axis_pos for f, _ in joint_constraints):
                joint_constraints.append((sim_size, cap))
        for name, low in axis_free:
            target = cap
            for form_c, lim_c in joint_constraints:
                if name in forms.names(form_c):
                    target = min(target, _joint_axis_target(form_c, lim_c))
            capped_axis_target[name] = max(low, target)
        if axis_bounded:
            high_env = {name: high for name, _, high in axis_bounded}
            for name, _ in axis_free:
                high_env[name] = capped_axis_target[name]
            for name, low, high in axis_bounded:
                target = high
                for form_c, lim_c in joint_constraints:
                    f_names = forms.names(form_c)
                    if name in f_names and all(n in high_env for n in f_names):
                        if forms.evaluate(form_c, high_env) > lim_c:
                            target = min(target, _joint_axis_target(form_c, lim_c))
                capped_axis_target[name] = max(low, min(high, target))
        # Compute effective cap from evaluated `sim_size` across axis base and asymmetric mid-probes.
        eval_cap = cap
        if isinstance(sim_size, PolyForm) and capped_axis_target and all(
            n in capped_axis_target for n in forms.names(sim_size)
        ):
            axis_env = {
                name: _align_residues(
                    capped_axis_target[name],
                    name,
                    facts,
                    divs,
                    high=capped_axis_target[name],
                )[0]
                for name in capped_axis_target
            }
            evals: list[int] = []
            v0 = forms.evaluate(sim_size, axis_env)
            if v0 >= 0 and _probe_consistent(axis_env, facts, sim_size):
                evals.append(v0)
            if len(axis_env) >= 2:
                for name in axis_env:
                    low_n = 0 if facts is None else facts._low.get(name, 0)
                    top_n = capped_axis_target[name]
                    mid = max(low_n, min(top_n, max(2, axis_env[name] // 2)))
                    if mid < axis_env[name]:
                        trial = {**axis_env, name: _align(mid, name, facts, high=top_n)}
                        vm = forms.evaluate(sim_size, trial)
                        if vm >= 0 and _probe_consistent(trial, facts, sim_size):
                            evals.append(vm)
            if evals:
                eval_cap = min(evals)
        max_var_coeff = max((abs(c) for mono, c in value.terms if mono), default=1)
        n_free = max(1, len(other_free))
        n_var_terms = max(1, sum(1 for mono, _ in value.terms if mono))
        max_other_low = max((lo for _, lo in other_free), default=0)
        max_other_bounded_high = max((h for _, _, h in other_bounded), default=0)
        if eval_cap <= 2:
            other_base = max(3, max_other_low, max_other_bounded_high + 1)
            other_high = other_base * max(3, max_var_coeff + 1)
        elif len(other_free) <= 1:
            root = _int_root(max(0, (eval_cap - 1) // max_var_coeff), max_deg)
            lo_eff = max(2, max_other_low)
            if root < lo_eff:
                other_base = lo_eff
            else:
                span_range = root - lo_eff
                other_base = lo_eff + span_range // 4
                q3 = lo_eff + (3 * span_range) // 4
                if q3 > other_base:
                    other_quartiles = (q3,)
            other_high = other_base
        else:
            ratio = max(3, max_var_coeff + 1)
            denom = (
                max_var_coeff * (ratio + n_free - 1)
                if max_deg == 1
                else max_var_coeff * max(ratio + n_free - 1, n_var_terms * ratio)
            )
            room_for_base = _int_root(max(0, (eval_cap - 1) // denom), max_deg)
            if room_for_base >= 2:
                other_base = max(2, room_for_base // 2)
                other_high = other_base * ratio
            else:
                root = _int_root(max(0, (eval_cap - 1) // max_var_coeff), max_deg)
                other_base = 2
                other_high = (
                    max(other_base + 1, min(root - other_base, other_base * ratio))
                    if root > other_base + 1
                    else other_base * ratio
                )
            if max_other_low > other_high and max_other_low < eval_cap:
                other_cross = min(eval_cap, max_other_low + max(1, (eval_cap - max_other_low) // 2))
        axis_base = eval_cap
        axis_high = eval_cap
    base: dict[str, int] = {}
    alt_residues: dict[str, tuple[int, ...]] = {}
    for name, _ in axis_free:
        if size_high is None:
            vals = _align_residues(axis_base, name, facts, divs)
        else:
            top = capped_axis_target[name]
            vals = _align_residues(top, name, facts, divs, high=top)
        base[name] = vals[0]
        if len(vals) > 1:
            alt_residues[name] = vals[1:]
    for name, _, high in axis_bounded:
        top = high if size_high is None else capped_axis_target[name]
        vals = _align_residues(top, name, facts, divs, high=top)
        base[name] = vals[0]
        if len(vals) > 1:
            alt_residues[name] = vals[1:]
    for name, _ in other_free:
        vals = _align_residues(other_base, name, facts, divs)
        base[name] = vals[0]
        if len(vals) > 1:
            alt_residues[name] = vals[1:]
    for name, _, high in other_bounded:
        vals = _align_residues(high, name, facts, divs, high=high)
        base[name] = vals[0]
        if len(vals) > 1:
            alt_residues[name] = vals[1:]
    probes: list[dict[str, int]] = [base]
    for name, extras in alt_residues.items():
        for v in extras:
            probes.append({**base, name: v})
    if len(alt_residues) >= 2:
        probes.append({**base, **{name: extras[0] for name, extras in alt_residues.items()}})
    if other_quartiles and len(other_free) == 1:
        name = other_free[0][0]
        for q in other_quartiles:
            for v in _align_residues(q, name, facts, divs):
                probes.append({**base, name: v})
    if size_high is None:
        if len(axis_free) >= 2:
            for name, _ in axis_free:
                step = 1 if facts is None else facts._divisors.get(name, 1)
                for v in _align_residues(max(axis_high, base[name] + step), name, facts, divs):
                    probes.append({**base, name: v})
        if len(axis_bounded) >= 2:
            for name, low, high in axis_bounded:
                mid = max(low, min(high, max(2, high // 2)))
                if mid < base[name]:
                    probes.append({**base, name: _align(mid, name, facts, high=high)})
    else:
        capped_axis_all = [(name, low, capped_axis_target[name]) for name, low in axis_free] + [
            (name, low, capped_axis_target[name]) for name, low, _ in axis_bounded
        ]
        if len(capped_axis_all) >= 2:
            for name, low, top in capped_axis_all:
                mid = max(low, min(top, max(2, base[name] // 2)))
                if mid < base[name]:
                    probes.append({**base, name: _align(mid, name, facts, high=top)})
    if len(other_free) >= 2:
        for name, _ in other_free:
            step = 1 if facts is None else facts._divisors.get(name, 1)
            for v in _align_residues(max(other_high, base[name] + step), name, facts, divs):
                probes.append({**base, name: v})
            if other_cross is not None and other_cross > base[name]:
                for v in _align_residues(other_cross, name, facts, divs):
                    probes.append({**base, name: v})
    if other_bounded:
        for name, low, high in other_bounded:
            probes.append({**base, name: _align(low, name, facts, high=high)})
        if len(other_bounded) >= 2:
            probes.append({**base, **{name: _align(low, name, facts, high=high) for name, low, high in other_bounded}})
    if axis_bounded and not axis_free and size_high is None:
        for name, low, high in axis_bounded:
            probes.append({**base, name: _align(low, name, facts, high=high)})
    signs: set[int] = set()
    for probe in probes:
        if not _probe_consistent(probe, facts, sim_size):
            continue
        evaluated = forms.evaluate(value, probe)
        signs.add((1 if evaluated >= 0 else -1) if zero_positive else ((evaluated > 0) - (evaluated < 0)))
        if 1 in signs and -1 in signs:
            return None
    if 1 in signs:
        return 1
    if -1 in signs:
        return -1
    return None


def bound_at(size: Dim, bound: Dim | None, forward: bool, default: Dim) -> tuple[Dim | None, bool]:
    """Where a start or a stop falls on an axis of `size`, and whether that formula holds at every size.

    A positive step clamps the bound to `[0, size]`, a negative one to
    `[-1, size - 1]`: `min(bound, last)` from 0 up and `max(size + bound,
    first)` below. `default` is where a bound of None falls. A bound that
    is a formula of either sign, such as `n - 1` or `-k`, is read with the
    sign it has on a long axis, and is not certain; so is one whose clamp
    depends on the size. Where that sign is not settled on a long axis,
    the bound is None.
    """
    if bound is None:
        return default, True
    lower: Dim = 0 if forward else -1
    upper = size if forward else add(size, -1)
    if never_negative(bound):
        if isinstance(bound, PolyForm) and never_positive(bound):
            bound = 0
        room = sub(upper, bound)
        if never_negative(room):
            return bound, True
        if never_positive(room):
            return upper, True
        # Past the end of the axis where the bound's names are large beside it, as `m` is for an axis of 3.
        room_sign = _long_axis_sign(room, upper, zero_positive=True)
        if room_sign is None:
            return None, False
        return (upper if room_sign < 0 else bound), False
    moved = _cancel(add(size, bound), ACTIVE.get())
    below = sub(moved, lower)
    if never_positive(bound) and never_positive(below):
        # At the first place, or before the start of the axis, as `-2*n` is for `n`: clamped there either way.
        return lower, True
    either = not never_positive(add(bound, 1))
    if either:
        bound_sign = _long_axis_sign(bound, size, zero_positive=True)
        if bound_sign is None:
            return None, False
        if bound_sign > 0:
            # Of either sign, and not negative on a long axis, `k - 1`: read as it is there, clamped to the axis.
            room = sub(upper, bound)
            if never_negative(room):
                return bound, False
            if never_positive(room):
                return upper, False
            room_sign = _long_axis_sign(room, upper, zero_positive=True)
            if room_sign is None:
                return None, False
            return (upper if room_sign < 0 else bound), False
    # Negative, or of either sign and negative on a long axis, `-k` or `1 - k`: counted from the end.
    if never_positive(below):
        return lower, not either
    if never_negative(below):
        return moved, not either
    # Before the start of a long axis, as `-n` of `n - 1` is, the bound is clamped to the first place.
    below_sign = _long_axis_sign(below, size, zero_positive=True)
    if below_sign is None:
        return None, False
    return (lower if below_sign < 0 else moved), False


def _remove_mono(mono: forms.Monomial, divisor: forms.Monomial) -> forms.Monomial | None:
    """Return `mono` with every atom in `divisor` removed once, or None if not divisible."""
    rest = list(mono)
    for atom in divisor:
        try:
            rest.remove(atom)
        except ValueError:
            return None
    return tuple(rest)


def _poly_divmod(numer: Dim, denom: PolyForm, lead_index: int = 0) -> tuple[Dim, Dim] | None:
    """Split `numer` as `q * denom + r` with polynomial division, or None when unresolvable."""
    exact = exact_div(numer, denom)
    if exact is not None:
        return exact, 0
    if isinstance(numer, int):
        return 0, numer
    if isinstance(numer, AnyDim) or not denom.terms:
        return None
    lead_mono, lead_coeff = denom.terms[lead_index]
    remainder = numer
    quotient = forms.ZERO
    for _ in range(4 * forms.MAX_TERMS):
        if not remainder.terms:
            break
        matched: tuple[forms.Monomial, int] | None = None
        for mono, c in remainder.terms:
            rest = _remove_mono(mono, lead_mono)
            if rest is None:
                continue
            if c % lead_coeff == 0:
                matched = (rest, c // lead_coeff)
                break
            if rest == () and len(denom.terms) == 1 and lead_coeff > 0 and c // lead_coeff != 0:
                matched = (rest, c // lead_coeff)
                break
        if matched is None:
            break
        rest, q = matched
        term = PolyForm(((rest, q),))
        quotient = forms.add(quotient, term)
        remainder = forms.sub(remainder, forms.mul(term, denom))
        if len(remainder.terms) > forms.MAX_TERMS or len(quotient.terms) > forms.MAX_TERMS:
            return None
    norm_q = normalize(quotient)
    norm_r = normalize(remainder)
    if isinstance(norm_q, AnyDim) or isinstance(norm_r, AnyDim):
        return None
    return norm_q, norm_r


def _poly_divmods(numer: Dim, denom: PolyForm) -> list[tuple[Dim, Dim]]:
    """Candidate `(q, r)` splits of `numer = q * denom + r`, independent of which term sorts first."""
    exact = exact_div(numer, denom)
    if exact is not None:
        return [(exact, 0)]
    if isinstance(numer, int):
        return [(0, numer)]
    if isinstance(numer, AnyDim) or not denom.terms:
        return []
    indices = [i for i, (mono, _) in enumerate(denom.terms) if mono] or [0]
    found: list[tuple[Dim, Dim]] = []
    for i in indices:
        dm = _poly_divmod(numer, denom, i)
        if dm is not None and dm not in found:
            found.append(dm)
    return found


def _symbolic_ceil_div(span: Dim, k: Dim) -> Dim | None:
    """Prove `ceil(span / k)` where `k` is already known to be at least 1, or return None."""

    def _check_pair(s: Dim, d: Dim) -> Dim | None:
        if isinstance(s, AnyDim) or isinstance(d, AnyDim):
            return None
        if isinstance(d, int):
            if d <= 0:
                return None
            if isinstance(s, int):
                return _ceil_div(s, d) if s > 0 else 0
            if never_negative(s):
                return _ceil_div(s, d)
            if never_positive(s):
                return 0
            return None
        for q, r in _poly_divmods(s, d):
            if r == 0:
                if never_negative(q):
                    return q
                continue
            if at_least(r, 1) and never_negative(sub(d, r)):
                if never_negative(q) or (never_negative(add(q, 1)) and never_negative(s)):
                    out = add(q, 1)
                    if not isinstance(out, AnyDim):
                        return out
            if (
                never_positive(r)
                and never_negative(add(sub(d, 1), r))
                and (at_least(q, 1) or (never_negative(q) and never_negative(s)))
            ):
                return q
        return None

    found = _check_pair(span, k)
    if found is not None:
        return found
    facts = ACTIVE.get()
    if facts is not None and facts._fixed:
        allowed = {*forms.names(span), *forms.names(k)}
        fallback: Dim | None = None
        for s_span, s_k in facts._ways(span, k):
            if (s_span, s_k) == (span, k):
                continue
            found = _check_pair(s_span, s_k)
            if found is not None:
                found = facts._prefer_names(found, allowed)
                if set(forms.names(found)) <= allowed:
                    return found
                if fallback is None:
                    fallback = found
        if fallback is not None:
            return fallback
    return None


def _symbolic_step_length(size: Dim, start: Dim | None, stop: Dim | None, step: Dim) -> Outcome[Dim]:
    """Prove the length of a slice with a non-integer symbolic step, or return Unknown.

    Never returns `Known` unless `step != 0` is proven, since callers such as
    `indexing._with_steps` rely on a zero-step slice not resolving to `Known`.
    """
    unknown: Outcome[Dim] = Unknown(f"a slice whose step is the size {fmt(step)} has no formula", Known(ANY))
    if isinstance(step, AnyDim):
        return unknown
    sign = step_sign(step)
    if sign == 0:
        raise ValueError("slice step cannot be zero")
    if sign is None:
        if (
            not isinstance(size, AnyDim)
            and bounds(size) == (0, 0)
            and unequal(step, 0)
            and LIBRARY.get().indexing.negative_step is None
        ):
            return Known(0)
        return unknown
    forward = sign == 1
    k = step if forward else neg(step)
    if isinstance(k, AnyDim):
        return unknown
    if not isinstance(size, AnyDim) and bounds(size) == (0, 0):
        return Known(0)
    if isinstance(size, AnyDim) or isinstance(start, AnyDim) or isinstance(stop, AnyDim):
        return unknown
    if _crossed(start, stop, sign):
        return Known(0)
    first, first_sure = bound_at(size, start, forward, 0 if forward else add(size, -1))
    last, last_sure = bound_at(size, stop, forward, size if forward else -1)
    if first_sure and first is not None and equal(first, size if forward else -1):
        return Known(0)
    if first is None or last is None or not (first_sure and last_sure):
        return unknown
    span = _cancel(sub(last, first) if forward else sub(first, last), ACTIVE.get())
    if isinstance(span, AnyDim):
        return unknown
    if (isinstance(span, int) and span <= 0) or (not isinstance(span, int) and never_positive(span)):
        return Known(0)
    count = _symbolic_ceil_div(span, k)
    return Known(count) if count is not None else unknown


def length(size: Dim, item: slice) -> Outcome[Dim]:
    """How many elements a slice selects from an axis: `indexing.slice_length` with its arguments read."""
    start, stop, step = (part(item.start), part(item.stop), part(item.step))
    if step == 0:
        raise ValueError("slice step cannot be zero")
    if step is not None and not isinstance(step, int):
        return _symbolic_step_length(size, start, stop, step)
    stride = 1 if step is None else step
    if not isinstance(size, AnyDim) and bounds(size) == (0, 0):
        # An empty axis, as the facts may hold a name to be: no slice selects anything.
        return Known(0)
    if isinstance(start, AnyDim) or isinstance(stop, AnyDim):
        return Unknown("a bound of the slice is not known", Known(ANY))
    if isinstance(start, (int, type(None))) and isinstance(stop, (int, type(None))):
        if isinstance(size, int):
            return Known(slice_count(size, slice(start, stop, stride)))
        if isinstance(size, PolyForm):
            low, high = bounds(size)
            if low is not None and low == high and low >= 0:
                return Known(slice_count(low, slice(start, stop, stride)))
    if isinstance(size, AnyDim):
        if start is None and stop is None and abs(stride) == 1:
            return Known(ANY)
        return Unknown("the size of the axis sliced is not known", Known(ANY))
    if isinstance(start, (int, type(None))) and isinstance(stop, (int, type(None))):
        return _integer_bounds(size, start, stop, stride)
    if _crossed(start, stop, stride):
        return Known(0)
    # Where each end falls, as a formula over the size, when one formula
    # holds for every assignment; `sure` records whether it does.
    forward = stride > 0
    first, first_sure = bound_at(size, start, forward, 0 if forward else add(size, -1))
    last, last_sure = bound_at(size, stop, forward, size if forward else -1)
    if first_sure and first is not None and equal(first, size if forward else -1):
        # The start is past the axis at every size, as `a` of at least 1 is for an axis of 1.
        return Known(0)
    if first is None or last is None:
        one = _sized_split(size, start, stop, stride)
        if isinstance(one, Known):
            return Known(one.value[0])
        return Unknown(f"the slice of an axis of size {fmt(size)} depends on how its bounds compare", None)
    span = _cancel(sub(last, first) if forward else sub(first, last), ACTIVE.get())
    if isinstance(span, AnyDim):
        return Unknown(f"the slice of an axis of size {fmt(size)} has no formula", Known(ANY))
    k = abs(stride)
    count: Dim = (_ceil_div(span, k) if span > 0 else 0) if isinstance(span, int) else _ceil_div(span, k)
    if first_sure and last_sure:
        if isinstance(span, int) or never_negative(span) or equal(span, size):
            # A span of the whole axis is never negative, as `(n - m)[-n:]` is.
            return Known(count)
        if never_positive(span):
            return Known(0)
    span_sign = _long_axis_sign(span, size)
    if span_sign is None:
        one = _sized_split(size, start, stop, stride)
        if isinstance(one, Known):
            return Known(one.value[0])
        return Unknown(f"the slice of an axis of size {fmt(size)} depends on how its bounds compare", None)
    crossed = span_sign < 0
    if crossed or isinstance(count, int) or (ACTIVE.get() is not None and never_positive(span)):
        # One length at every size is likely here, as for a start past the end: the cases say whether.
        one = _sized_split(size, start, stop, stride)
        if isinstance(one, Split) and (facts := ACTIVE.get()) is not None:
            one = Cases((one,)).under(facts)  # type: ignore[assignment]
        if isinstance(one, Known):
            return Known(one.value[0])
    if crossed:
        # The ends cross on a long axis: no element is selected.
        count = 0
    if crossed or count == 0:
        reason = f"the slice selects 0 elements only when its bounds leave none on an axis of size {fmt(size)}"
    elif _sign_only_bounds(size, start, stop, forward, first_sure, last_sure) and (
        isinstance(span, int) or never_negative(span)
    ):
        reason = (
            f"the slice selects {fmt(count)} elements only when its bounds keep their sign "
            f"on an axis of size {fmt(size)}"
        )
    else:
        reason = f"the slice selects {fmt(count)} elements only when the axis, of size {fmt(size)}, is long enough"
    return Unknown(reason, Known(count))


def _sign_only_bounds(
    size: Dim,
    start: Dim | None,
    stop: Dim | None,
    forward: bool,
    first_sure: bool,
    last_sure: bool,
) -> bool:
    """Whether every uncertain bound depends only on its own sign, not on the axis being long enough."""
    lower: Dim = 0 if forward else -1
    any_unsure = False
    for bound, sure in ((start, first_sure), (stop, last_sure)):
        if sure or bound is None:
            continue
        any_unsure = True
        if never_negative(bound) or never_positive(add(bound, 1)):
            return False
        if not (never_positive(bound) and never_negative(sub(add(size, bound), lower))):
            return False
    return any_unsure


def length_split(size: Dim, item: slice) -> Split | Known[Sizes] | Refused | None:
    """The cases of a slice of an axis whose size is a formula.

    Python clamps each end of a slice to the axis, and which way it clamps
    changes at a few sizes set by the bounds. Between two of those sizes,
    each end is a constant or the size plus a constant, so the length is a
    constant or one formula in the size. Each stretch of sizes is a case:
    `a[:5]` is 5 where the axis has at least 5 elements, and the size of
    the axis where it has at most 4.
    """
    start, stop, step = (part(item.start), part(item.stop), part(item.step))
    if isinstance(size, AnyDim) or any(isinstance(one, AnyDim) for one in (start, stop, step)):
        return None
    if not isinstance(step, (int, type(None))):
        ans = _symbolic_step_length(size, start, stop, step)
        return Known((ans.value,)) if isinstance(ans, Known) else None
    stride = 1 if step is None else step
    if not isinstance(start, (int, type(None))) or not isinstance(stop, (int, type(None))):
        return _sized_split(size, start, stop, stride)
    if isinstance(size, int):
        return Known((slice_count(size, slice(start, stop, stride)),))
    found = _stretch_lengths(size, start, stop, stride)
    cases: list[Case[Sizes]] = []
    for low, high, count in reversed(found):
        when = compare(size, ">=", low)
        if high is not None:
            when = all_of(when, compare(size, "<=", high))
        cases.append(Case(when, Known((count,))))
    return split(cases)


Stretch = tuple[int, int | None, Dim, tuple[int, int] | None]
"""Sizes from `low` to `high` (None: no end), the slice's length there, and its rate `(a, b)`, where the
length is `ceil((a*size + b) / k)`, or None where it is a constant."""


def _combine_congruence(m1: int, r1: int, m2: int, r2: int) -> tuple[int, int]:
    """Combine `x ≡ r1 (mod m1)` and `x ≡ r2 (mod m2)` via the Chinese remainder theorem."""
    if m1 <= 1:
        return m2, r2
    if m2 <= 1:
        return m1, r1
    g = gcd(m1, m2)
    if (r2 - r1) % g != 0:
        return (m1, r1) if m1 >= m2 else (m2, r2)
    m = (m1 // g) * m2
    t = (((r2 - r1) // g) * pow(m1 // g, -1, m2 // g)) % (m2 // g)
    return m, (r1 + m1 * t) % m


def _size_congruence(size: Dim, facts: Facts | None) -> tuple[int, int]:
    """Return `(mod, rem)` such that `size ≡ rem (mod mod)` holds under `facts`."""
    if not isinstance(size, PolyForm):
        return 1, 0
    divisors = {} if facts is None else facts._divisors
    candidates: list[PolyForm] = [size]
    if facts is not None and facts._fixed:
        simplified = facts.simplify(size)
        if isinstance(simplified, PolyForm) and simplified != size:
            candidates.append(simplified)
    m, r = 1, 0
    for form in candidates:
        step = _form_divisor(form, divisors)
        if step > 1:
            m, r = _combine_congruence(m, r, step, forms.constant(form) % step)
    return m, r


def _stretch_lengths(
    size: Dim, start: int | None, stop: int | None, stride: int, least: int = 0, most: int | None = None
) -> list[tuple[int, int | None, Dim]]:
    """The length of a slice with integer bounds on each stretch of sizes, as `(low, high, length)`.

    The stretches run from size `least` up to `most`, or with no end, and
    two next to each other never have the same length. Unreachable residues
    under divisor, excluded-value, and singleton `can_be` constraints are
    omitted so adjacent stretches can merge.
    """
    marks = {least}
    for bound in (start, stop):
        if bound is not None:
            marks.update(v for v in (bound, bound + 1, -bound, -bound - 1) if v >= least)
    # Where the span crosses the point below which the length is 0.
    k = abs(stride)
    for low, _ in _stretches(marks):
        alpha, beta = _span(low, start, stop, stride)
        if alpha == 1:
            marks.add(max(least, 1 - k - beta))
        elif alpha == -1:
            marks.add(max(least, beta + k))
    facts = ACTIVE.get()
    mod_step, rem = _size_congruence(size, facts)
    linear: tuple[str, int, int] | None = None
    excluded: frozenset[int] = frozenset()
    if facts is not None and facts._excluded and isinstance(size, PolyForm):
        linear = forms.as_linear(size)
        if linear is None and facts._fixed:
            simplified = facts.simplify(size)
            if isinstance(simplified, PolyForm):
                linear = forms.as_linear(simplified)
        if linear is not None:
            excluded = facts._excluded.get(linear[0], frozenset())
    found: list[Stretch] = []
    for low, high in _stretches(marks):
        if most is not None:
            if low > most:
                break
            high = most if high is None else min(high, most)
        if mod_step > 1:
            first = low + (rem - low) % mod_step
            if high is not None:
                last = high - (high - rem) % mod_step
                if first > last:
                    continue
                low, high = first, last
            else:
                low = first
        if linear is not None and excluded:
            _, a, c = linear
            step_by = mod_step if mod_step > 1 else 1
            while (high is None or low <= high) and (low - c) % a == 0 and (low - c) // a in excluded:
                low += step_by
            if high is not None:
                while low <= high and (high - c) % a == 0 and (high - c) // a in excluded:
                    high -= step_by
                if low > high:
                    continue
        if high is not None and low == high and isinstance(size, PolyForm) and not can_be(size, low):
            continue
        alpha, beta = _span(low, start, stop, stride)
        entry: Stretch
        if alpha == 0 or alpha * low + beta <= -k:
            entry = (low, high, max(0, -(-(alpha * low + beta) // k)), None)
        elif alpha == 1:
            entry = (low, high, floordiv(add(size, beta + k - 1), k), (alpha, beta))
        else:
            entry = (low, high, floordiv(sub(beta + k - 1, size), k), (alpha, beta))
        if found and found[-1][2] == entry[2]:
            found[-1] = (found[-1][0], high, entry[2], entry[3])
        else:
            found.append(entry)
    joined: list[Stretch] = []
    for entry in found:
        while joined:
            both = _joined(joined[-1], entry, k)
            if both is None:
                break
            joined.pop()
            entry = both
        joined.append(entry)
    out: list[tuple[int, int | None, Dim]] = []
    for entry in joined:
        # A formula that is one integer on all of its stretch is that integer, as `(n - 1)//2 - n + 1` is 0 for
        # `n` of 1 or 2: where the facts bound the size, the formula need not hold beyond them.
        constant = _constant(entry, k)
        count = entry[2] if constant is None else constant
        if out and out[-1][2] == count:
            out[-1] = (out[-1][0], entry[1], count)
        else:
            out.append((entry[0], entry[1], count))
    return out


def _joined(before: Stretch, after: Stretch, k: int) -> Stretch | None:
    """Two stretches next to each other as one, where one length holds on both, or None.

    A formula that is one integer on its stretch, as `2 - n` is 0 where
    `n` is 2, is that integer. A formula that also gives the integer of
    the stretch beside it, as `n // 2` gives 0 at size 0, holds on both.
    """
    one, other = _constant(before, k), _constant(after, k)
    if one is not None and one == other:
        return (before[0], after[1], one, None)
    for value, ends, formula in ((one, before, after), (other, after, before)):
        rate = formula[3]
        if value is not None and rate is not None and ends[1] is not None:
            if all(-(-(rate[0] * v + rate[1]) // k) == value for v in (ends[0], ends[1])):
                return (before[0], after[1], formula[2], rate)
    return None


def _constant(stretch: Stretch, k: int) -> int | None:
    """The length on a stretch where it is one integer: a constant, or a rate equal at both ends of the stretch.

    A rate never falls or never rises, so equal at both ends it is equal on all of it.
    """
    low, high, count, rate = stretch
    if rate is None:
        return cast(int, count)
    if high is None:
        return None
    first, last = (-(-(rate[0] * v + rate[1]) // k) for v in (low, high))
    return first if first == last else None


def _integer_bounds(size: Dim, start: int | None, stop: int | None, stride: int) -> Outcome[Dim]:
    """A slice with integer bounds of an axis whose size is a formula, by its stretches of sizes.

    Only the sizes the axis can take, by its bounds, are read. One length
    on all of them is the answer. Otherwise the likely reading is the
    length on a long axis, the last stretch, which is never negative.
    """
    low, high = bounds(size)
    least = 0 if low is None else max(0, low)
    found = _stretch_lengths(size, start, stop, stride, least, None if high is None or high < least else high)
    if not found:
        return Unknown(
            f"the slice over an axis of size {fmt(size)} has no reachable sizes",
            Known(ANY),
        )
    if len(found) == 1:
        return Known(found[0][2])
    likely = found[-1][2]
    if stride < 0 and (start is not None or stop is not None):
        reason = f"a backward slice with bounds over an axis of size {fmt(size)} has no one formula"
    else:
        reason = f"the slice selects {fmt(likely)} elements only when the axis, of size {fmt(size)}, is long enough"
    return Unknown(reason, Known(likely))


def _sized_split(size: Dim, start: Dim | None, stop: Dim | None, stride: int) -> Split | Known[Sizes] | Refused | None:
    """The cases of a slice with a bound that is a size: each end clamped one way or the other.

    An end that is never negative is the bound where it is at most the
    last place, and the last place beyond. One never above -1 counts from
    the end. One of either sign has both. Each pair of ends gives the
    length, or 0 where they cross.
    """
    forward = stride > 0
    starts = _clamped(size, start, forward, 0 if forward else add(size, -1))
    stops = _clamped(size, stop, forward, size if forward else -1)
    if starts is None or stops is None:
        return None
    facts = ACTIVE.get()
    k = abs(stride)
    cases: list[Case[Sizes]] = []
    for when_start, first in starts:
        for when_stop, last in stops:
            when = all_of(when_start, when_stop)
            span = _cancel(sub(last, first) if forward else sub(first, last), facts)
            count = _ceil_div(span, k)
            if isinstance(span, AnyDim) or isinstance(count, AnyDim):
                # Past `forms.MAX_TERMS` terms, which a condition cannot mention: no cases.
                return None
            if never_positive(span):
                cases.append(Case(when, Known((0,))))
            elif never_negative(span) and (when == TRUE or facts is None):
                cases.append(Case(when, Known((count,))))
            else:
                pos = all_of(when, compare(span, ">=", 1))
                if pos == FALSE:
                    cases.append(Case(when, Known((0,))))
                elif never_negative(span):
                    cases.append(Case(when, Known((count,))))
                else:
                    cases.append(Case(pos, Known((count,))))
                    cases.append(Case(all_of(when, compare(span, "<=", 0)), Known((0,))))
    return split(cases)


def _clamped(size: Dim, bound: Dim | None, forward: bool, default: Dim) -> list[tuple[Condition, Dim]] | None:
    """Where one end of a slice falls, by cases: `bound_at` with a case for each way it clamps.

    From 0 up the bound is `min(bound, last)`, below it `max(size + bound,
    first)`, where a positive step's places run from 0 to `size` and a
    negative one's from -1 to `size - 1`. None where a formula has more
    than `forms.MAX_TERMS` terms, and so is `ANY`, which a condition
    cannot mention.
    """
    if bound is None:
        return [(TRUE, default)]
    lower: Dim = 0 if forward else -1
    upper = size if forward else add(size, -1)
    moved, past = _cancel(add(size, bound), ACTIVE.get()), add(upper, 1)
    if isinstance(moved, AnyDim) or isinstance(past, AnyDim) or isinstance(upper, AnyDim):
        return None
    ahead: list[tuple[Condition, Dim]] = [(compare(bound, "<=", upper), bound), (compare(bound, ">=", past), upper)]
    behind: list[tuple[Condition, Dim]] = [
        (compare(moved, ">=", lower), moved),
        (compare(moved, "<=", add(lower, -1)), lower),
    ]
    if never_negative(bound):
        return ahead
    if never_positive(add(bound, 1)):
        return behind
    return [
        (all_of(compare(bound, ">=", 0), ahead[0][0]), bound),
        ahead[1],
        (all_of(compare(bound, "<=", -1), behind[0][0]), moved),
        behind[1],
    ]


def _stretches(marks: set[int]) -> list[tuple[int, int | None]]:
    """The stretches of sizes between the marks: `[(0, 2), (3, 4), (5, None)]` for marks 0, 3 and 5."""
    ordered = sorted(marks)
    return [(low, ordered[i + 1] - 1 if i + 1 < len(ordered) else None) for i, low in enumerate(ordered)]


def _span(size: int, start: int | None, stop: int | None, stride: int) -> tuple[int, int]:
    """The distance a slice covers at an axis of this size, as `(a, b)` for `a*size + b`.

    It is the stop less the start for a positive step and the start less
    the stop for a negative one, each end clamped as `slice.indices` does.
    The pair holds for every size between the same two marks.
    """
    first = _end(size, start, stride, is_start=True)
    last = _end(size, stop, stride, is_start=False)
    if stride < 0:
        first, last = last, first
    return last[0] - first[0], last[1] - first[1]


def _end(size: int, bound: int | None, stride: int, is_start: bool) -> tuple[int, int]:
    """Where a start or a stop falls, as `(a, b)` for `a*size + b`: CPython's `PySlice_AdjustIndices`.

    The integer form of `bound_at`, at every size between the same two marks.
    """
    forward = stride > 0
    lower, upper = ((0, 0), (1, 0)) if forward else ((0, -1), (1, -1))
    if bound is None:
        return lower if is_start == forward else upper
    if bound < 0:
        return lower if size + bound < lower[1] else (1, bound)
    return upper if bound > size + upper[1] else (0, bound)


def _crossed(start: Dim | None, stop: Dim | None, stride: int) -> bool:
    """Whether a slice selects nothing at every size: two bounds of one sign, the stop not past the start.

    Python clamps a bound of either sign to the axis without changing the
    order of two bounds of the same sign.
    """
    if start is None or stop is None:
        return False
    if equal(start, stop):
        return True
    if not never_positive(sub(stop, start) if stride > 0 else sub(start, stop)):
        return False
    if never_negative(start) and never_negative(stop):
        return True
    return never_positive(add(start, 1)) and never_positive(add(stop, 1))


def _ceil_div(value: Dim, stride: int) -> Dim:
    if stride == 1:
        return value
    return floordiv(add(value, stride - 1), stride)
