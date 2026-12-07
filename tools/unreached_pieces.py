"""Which pieces the sizes 0 to 3 never enter, for the questions the property tests draw.

A piece is a set of sizes on which every comparison the NumPy call makes
comes out the same (`Compares` in `tests/deciding.py`). For each question of
the trial (`broadcast`, `index` with slices, `reduce`) the report works out
every piece, from a set of assignments that enters them all, and the pieces
the tests of `tests/test_shape_rules.py` enter: every assignment of the sizes
0 to 3 to the names, leaving out those where a size is over 12. What is left
was never compared with NumPy there.

Run it from the root of the repository:

    uv run python -m tools.unreached_pieces [examples]

`examples` is how many questions to draw, 2000 by default. The draw is the
same on every run.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from collections.abc import Sequence

from hypothesis import HealthCheck, given, settings
from tests.deciding import Compares, Decided, Piece, deciding_set, pieces_at
from tests.oracle import assignments, at
from tests.test_deciding import Question, trial

import shaperules as sr
from shaperules import Known, Refused

Row = tuple[Question, set[Piece], set[Piece], dict[Piece, dict[str, int]]] | tuple[Question, str]
"""A question with every piece, those never entered and a place in each; or with why its pieces were not worked out."""


def describe(where: Piece, question: Question) -> str:
    """A piece in words: the range of each size compared with constants, and which compared sizes are equal."""
    compares: Compares = question.compares
    axes = sorted((i, j) for i, shape in enumerate(question.inputs) for j in range(len(shape)))
    parts = []
    for (i, j), reached in zip(axes, where[0], strict=True):
        constants = compares.below.get((i, j), ())
        if not constants:
            continue
        low = constants[reached - 1] if reached else 0
        size = question.inputs[i][j]
        parts.append(f"{size} >= {low}" if reached == len(constants) else f"{low} <= {size} < {constants[reached]}")
    for ((a, b), (c, d)), equal in zip(compares.equal, where[1], strict=True):
        if equal and question.inputs[a][b] != question.inputs[c][d]:
            parts.append(f"{question.inputs[a][b]} == {question.inputs[c][d]}")
    return ", ".join(parts) or "(no comparison)"


def survey(count: int) -> list[Row]:
    """For each question drawn: every piece, the pieces never entered, and a place in each of those."""
    rows: list[Row] = []

    @settings(
        max_examples=count, derandomize=True, database=None, deadline=None, suppress_health_check=list(HealthCheck)
    )
    @given(trial())
    def look(question: Question) -> None:
        found = deciding_set(question.inputs, None, question.compares)
        if not isinstance(found, Decided):
            rows.append((question, found.kind))
            return
        every = pieces_at(question.inputs, found.points, question.compares)
        small = pieces_at(question.inputs, list(assignments(*question.inputs)), question.compares, limit=12)
        missing = every - small
        places: dict[Piece, dict[str, int]] = {}
        for sizes in found.points:
            actual = [at(shape, sizes, limit=10**9) for shape in question.inputs]
            if any(shape is None for shape in actual):
                continue
            here = pieces_at(question.inputs, [sizes], question.compares)
            for p in here & missing:
                places.setdefault(p, sizes)
        rows.append((question, every, missing, places))

    look()
    return rows


def report(rows: Sequence[Row]) -> str:
    """The table, then a few examples for each rule."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[str, list[str]] = defaultdict(list)
    reasons: Counter[str] = Counter()
    for row in rows:
        if len(row) == 2:
            question, kind = row
            counts[question.rule]["questions"] += 1
            counts[question.rule]["not worked out"] += 1
            reasons[kind] += 1
            continue
        question, every, missing, places = row
        tally = counts[question.rule]
        tally["questions"] += 1
        tally["pieces"] += len(every)
        tally["pieces never entered"] += len(missing)
        if missing:
            tally["questions with one"] += 1
            if isinstance(question.answer, (Known, Refused)):
                tally["... answered Known or Refused"] += 1
            shown = examples[question.rule]
            if len(shown) < 4 and not any(line.startswith(f"  {question.call}:") for line in shown):
                p = min(missing)
                shown.append(
                    f"  {question.call}: {describe(p, question)}, as at {places[p]}; the rule said "
                    f"{_short(question.answer)}"
                )
    columns = [
        "questions",
        "not worked out",
        "pieces",
        "pieces never entered",
        "questions with one",
        "... answered Known or Refused",
    ]
    lines = ["| Rule | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for rule in sorted(counts):
        lines.append(f"| {rule} | " + " | ".join(str(counts[rule][c]) for c in columns) + " |")
    if reasons:
        lines.append("")
        lines.append("Not worked out: " + ", ".join(f"{n} with {kind}" for kind, n in reasons.most_common()) + ".")
    for rule in sorted(examples):
        lines.append("")
        lines.append(f"{rule}:")
        lines.extend(examples[rule])
    return "\n".join(lines)


def _short(answer: sr.Outcome[sr.Shape]) -> str:
    if isinstance(answer, Known):
        return f"Known {sr.fmt_shape(answer.value)}"
    if isinstance(answer, Refused):
        return f"Refused ({answer.refusal.raises})"
    return "Unknown"


def main(argv: Sequence[str]) -> None:
    count = int(argv[1]) if len(argv) > 1 else 2000
    print(report(survey(count)))


if __name__ == "__main__":
    main(sys.argv)
