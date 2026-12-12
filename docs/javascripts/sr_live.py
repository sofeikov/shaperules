"""The Python side of the site's live examples.

This one file runs in two places. The browser fetches it and runs it on Pyodide, for the Run
control of every example, the playground and the "Ask a rule" widget. The documentation build
(`tools/docs_hooks.py`) imports it too, to compute the answers a page shows before Python has
loaded, so that nothing on a page is typed by hand.

Every function the page calls takes and returns JSON text, so no Python object crosses to
JavaScript.
"""
from __future__ import annotations

import ast
import contextlib
import doctest
import io
import json
import re
import time
import traceback
from collections.abc import Callable
from typing import Any

import shaperules as sr

FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
CHECKER = doctest.OutputChecker()
PARSER = doctest.DocTestParser()


# Running code as a console would


def _single(code: Any, namespace: dict[str, Any]) -> tuple[str, str | None]:
    """Run one statement as the console runs it: what it printed, and the exception's last line if it raised."""
    out = io.StringIO()
    raised = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            exec(compile(code, "<live>", "single"), namespace)
        except BaseException as error:  # noqa: BLE001 - a console shows every exception
            raised = "".join(traceback.format_exception_only(type(error), error))
    got = out.getvalue()
    if raised is not None:
        got += "Traceback (most recent call last):\n  ...\n" + raised
    return got, raised


def _prompted(source: str) -> list[str]:
    lines = source.rstrip("\n").split("\n")
    return [(">>> " if i == 0 else "... ") + line for i, line in enumerate(lines)]


def _doctest_cells(text: str, namespace: dict[str, Any]) -> list[dict[str, Any]]:
    cells = []
    for example in PARSER.get_examples(text):
        if example.options.get(doctest.SKIP):
            continue
        got, raised = _single(example.source, namespace)
        if example.exc_msg is not None:
            ok = raised is not None and CHECKER.check_output(example.exc_msg, raised.split("\n", 1)[0] + "\n", FLAGS)
        else:
            ok = raised is None and CHECKER.check_output(example.want, got, FLAGS)
        lines = _prompted(example.source)
        cells.append({"lines": lines, "got": got, "want": example.want, "ok": ok, "error": raised is not None})
    return cells


def _code_cells(code: str, namespace: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        message = "".join(traceback.format_exception_only(type(error), error))
        return [{"lines": [], "got": message, "want": None, "ok": None, "error": True}]
    lines = code.split("\n")
    cells = []
    start = 0
    for node in tree.body:
        first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))]) - 1
        end = node.end_lineno or node.lineno
        shown = [">>> " + line for line in lines[start:first] if line.strip()]
        shown += _prompted("\n".join(lines[first:end]))
        got, raised = _single(ast.Interactive(body=[node]), namespace)
        cells.append({"lines": shown, "got": got, "want": None, "ok": None, "error": raised is not None})
        start = end
    return cells


def run(request: str) -> str:
    """Run the blocks of a page in one namespace, and answer with what the last one printed.

    The request holds `prior`, the blocks above the one asked for, and `target`. A block is
    `{"doctest": text}`, an example as the page shows it, or `{"code": text}`, plain statements.
    The answer holds one cell per statement of the target: its lines with their prompts, what it
    printed, and for an example whether that is what the page says.
    """
    asked = json.loads(request)
    namespace: dict[str, Any] = {"__name__": "__main__"}
    began = time.perf_counter()
    cells: list[dict[str, Any]] = []
    for block in [*asked.get("prior", []), asked["target"]]:
        if "doctest" in block:
            cells = _doctest_cells(block["doctest"], namespace)
        else:
            cells = _code_cells(block["code"], namespace)
    checked = [cell["ok"] for cell in cells if cell["ok"] is not None]
    return json.dumps(
        {"cells": cells, "ok": all(checked) if checked else None, "seconds": time.perf_counter() - began}
    )


def sources(text: str) -> str:
    """The statements of an example, without prompts and without the output the page shows."""
    return "".join(example.source for example in PARSER.get_examples(text))


# Asking one rule of four libraries

LIBRARIES: list[tuple[str, str, Callable[[], Any]]] = [
    ("NumPy", "sr", lambda: sr),
    ("JAX", 'sr.library("jax")', lambda: sr.library("jax")),
    ("torch", 'sr.library("torch")', lambda: sr.library("torch")),
    ("MLX", 'sr.library("mlx")', lambda: sr.library("mlx")),
]

REDUCTIONS = ["sum", "mean", "max", "min", "prod", "std", "var", "any", "all", "argmax", "argmin"]
UFUNCS = ["add", "subtract", "multiply", "true_divide", "floor_divide", "power", "sqrt", "exp", "greater"]
DTYPE_REDUCTIONS = ["sum", "prod", "mean", "max", "min", "std", "any", "all"]


def _field(name: str, kind: str, default: str = "", label: str | None = None, **more: Any) -> dict[str, Any]:
    return {"name": name, "kind": kind, "default": default, "label": label or name, **more}


RULES: list[dict[str, Any]] = [
    {
        "name": "broadcast",
        "numpy": "a + b, np.broadcast_shapes(a, b)",
        "fields": [_field("a", "shape", "n"), _field("b", "shape", "3"), _field("c", "shape", optional=True)],
        "facts": True,
    },
    {
        "name": "matmul",
        "numpy": "a @ b",
        "fields": [_field("a", "shape", "batch, n, 64"), _field("b", "shape", "64, 10")],
        "facts": True,
    },
    {
        "name": "reshape",
        "numpy": "a.reshape(newshape)",
        "fields": [_field("a", "shape", "batch, 28, 28"), _field("newshape", "dims", "batch, -1")],
        "facts": True,
    },
    {
        "name": "index",
        "numpy": "a[key]",
        "fields": [_field("a", "shape", "n, 3"), _field("key", "key", "::2", placeholder="1:-1, None, ...")],
        "facts": True,
    },
    {
        "name": "concatenate",
        "numpy": "np.concatenate([a, b], axis)",
        "fields": [_field("a", "shape", "n, 3"), _field("b", "shape", "m, 3"), _field("axis", "axis", "0")],
        "facts": True,
    },
    {
        "name": "stack",
        "numpy": "np.stack([a, b], axis)",
        "fields": [_field("a", "shape", "n, 3"), _field("b", "shape", "n, 3"), _field("axis", "axis", "0")],
        "facts": True,
    },
    {
        "name": "squeeze",
        "numpy": "np.squeeze(a, axis)",
        "fields": [_field("a", "shape", "3, 4"), _field("axis", "axis", "0", optional=True)],
        "facts": True,
    },
    {
        "name": "expand_dims",
        "numpy": "np.expand_dims(a, axis)",
        "fields": [_field("a", "shape", "n, 3"), _field("axis", "axis", "-1")],
        "facts": True,
    },
    {
        "name": "transpose",
        "numpy": "a.transpose(axes), a.T",
        "fields": [_field("a", "shape", "batch, n, 3"), _field("axes", "axis", "0, 2, 1", optional=True)],
        "facts": True,
    },
    {
        "name": "reduce_shape",
        "numpy": "np.sum(a, axis, keepdims=...) and the like",
        "fields": [
            _field("name", "choice", "sum", label="reduction", choices=REDUCTIONS),
            _field("a", "shape", "batch, n, 3"),
            _field("axis", "axis", "-1", optional=True),
            _field("keepdims", "bool", "", label="keepdims"),
        ],
        "facts": True,
    },
    {
        "name": "result_type",
        "numpy": "np.result_type(a, b)",
        "fields": [_field("a", "dtype", "int64"), _field("b", "dtype", "float32"), _field("c", "dtype", optional=True)],
        "facts": False,
    },
    {
        "name": "ufunc_dtype",
        "numpy": "(a / b).dtype and the like",
        "fields": [
            _field("name", "choice", "true_divide", label="ufunc", choices=UFUNCS),
            _field("a", "dtype", "int32"),
            _field("b", "dtype", "int32", optional=True),
        ],
        "facts": False,
    },
    {
        "name": "reduce_dtype",
        "numpy": "np.sum(a).dtype and the like",
        "fields": [
            _field("name", "choice", "sum", label="reduction", choices=DTYPE_REDUCTIONS),
            _field("a", "dtype", "int8"),
        ],
        "facts": False,
    },
    {
        "name": "can_cast",
        "numpy": "np.can_cast(source, target)",
        "fields": [_field("source", "dtype", "int64"), _field("target", "dtype", "float32")],
        "facts": False,
    },
]

REPAIRED = {"broadcast", "matmul", "concatenate", "stack"}

PRESETS: list[dict[str, Any]] = [
    {"label": "Sizes as names", "rule": "matmul", "values": {"a": "batch, n, 64", "b": "64, 10"}},
    {"label": "A formula", "rule": "index", "values": {"a": "n, 3", "key": "::2"}},
    {"label": "A doubt", "rule": "broadcast", "values": {"a": "n", "b": "3"}},
    {"label": "A repair", "rule": "broadcast", "values": {"a": "n", "b": "n, k"}},
    {"label": "The empty batch", "rule": "reshape", "values": {"a": "batch, 28, 28", "newshape": "batch, -1"}},
    {
        "label": "With a fact",
        "rule": "reshape",
        "values": {"a": "batch, 28, 28", "newshape": "batch, -1"},
        "facts": "batch >= 1",
    },
    {"label": "Refused", "rule": "matmul", "values": {"a": "2, 3", "b": "4, 5"}},
    {"label": "Any leading axes", "rule": "matmul", "values": {"a": "*B, n, 64", "b": "64, 10"}},
    {"label": "Types differ", "rule": "result_type", "values": {"a": "int64", "b": "float32"}},
    {"label": "squeeze differs", "rule": "squeeze", "values": {"a": "3, 4", "axis": "0"}},
    {"label": "A reversed slice", "rule": "index", "values": {"a": "5", "key": "::-1"}},
    {"label": "A boolean index", "rule": "index", "values": {"a": "5", "key": "True"}},
]

# One question, four libraries: the rows of the home page's table.
COMPARE = [
    'sr.result_type("int64", "float32")',
    'sr.ufunc_dtype("true_divide", "int32", "int32")',
    'sr.reduce_dtype("sum", "int8")',
    "sr.squeeze((3, 4), 0)",
    "sr.index((5,), slice(None, None, -1))",
    "sr.index((5,), True)",
    'sr.product_dtype("matmul", "int32", "int32")',
    'sr.matmul(("batch", "n", 64), (64, 10))',
]


class _Key:
    def __getitem__(self, key: Any) -> Any:
        return key


def _split(text: str) -> list[str]:
    """The items of a list written with commas, leaving the commas inside brackets alone."""
    items, depth, item = [], 0, ""
    for char in text:
        depth += char in "([{"
        depth -= char in ")]}"
        if char == "," and depth == 0:
            items.append(item)
            item = ""
        else:
            item += char
    return [stripped for stripped in (piece.strip() for piece in [*items, item]) if stripped]


def _unwrapped(text: str) -> str:
    """The text without one pair of brackets around all of it."""
    text = text.strip()
    if not (text[:1] in "([" and text[-1:] in ")]"):
        return text
    depth = 0
    for at, char in enumerate(text):
        depth += char in "(["
        depth -= char in ")]"
        if depth == 0 and at < len(text) - 1:
            return text
    return text[1:-1]


def _sizes(text: str) -> tuple[Any, ...]:
    sizes: list[Any] = []
    for item in _split(_unwrapped(text)):
        item = item.strip("'\"")
        try:
            sizes.append(int(item))
        except ValueError:
            sizes.append(item)
    return tuple(sizes)


def _axis(text: str) -> Any:
    if text.strip() == "None":
        return None
    items = [int(item) for item in _split(_unwrapped(text))]
    return items[0] if len(items) == 1 and "," not in text else tuple(items)


def _dtype(text: str) -> Any:
    text = text.strip().strip("'\"")
    if text in ("int", "float", "complex"):
        return {"int": int, "float": float, "complex": complex}[text]
    for number in (int, float, complex):
        try:
            return number(text)
        except ValueError:
            pass
    return text


def _key(text: str) -> Any:
    return eval(f"_key[{text}]", {"__builtins__": {}}, {"_key": _Key(), "IntArray": sr.IntArray, "Mask": sr.Mask})


READ: dict[str, Callable[[str], Any]] = {
    "shape": _sizes,
    "dims": _sizes,
    "axis": _axis,
    "dtype": _dtype,
    "key": _key,
    "choice": str,
    "bool": lambda text: text == "true",
}


def _show(value: Any) -> str:
    """A value as Python source, the way the documentation writes it."""
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, type):
        return value.__name__
    if value is Ellipsis:
        return "..."
    if isinstance(value, tuple):
        return "(" + ", ".join(_show(item) for item in value) + ("," if len(value) == 1 else "") + ")"
    if isinstance(value, list):
        return "[" + ", ".join(_show(item) for item in value) + "]"
    return repr(value)


FACT = re.compile(r"^\s*([A-Za-z_]\w*)\s*(>=|<=|==)\s*(.+?)\s*$")


def _facts(text: str) -> tuple[Any, str]:
    facts, shown = sr.Facts(), "sr.Facts()"
    for item in _split(text):
        found = FACT.match(item)
        if not found:
            raise ValueError(f"cannot read the fact {item!r}: write name >= 1, name <= 64 or name == other")
        name, sign, other = found.groups()
        bound: Any = int(other) if re.fullmatch(r"-?\d+", other) else other
        method = {">=": "at_least", "<=": "at_most", "==": "equal"}[sign]
        facts = getattr(facts, method)(name, bound)
        shown += f".{method}({_show(name)}, {_show(bound)})"
    return facts, shown


def _arguments(rule: dict[str, Any], values: dict[str, str]) -> tuple[list[Any], dict[str, Any]]:
    read: dict[str, Any] = {}
    for field in rule["fields"]:
        text = str(values.get(field["name"], "")).strip()
        if field["kind"] == "bool":
            read[field["name"]] = text == "true"
        elif not text and field["kind"] in ("shape", "dims") and not field.get("optional"):
            read[field["name"]] = ()
        elif text:
            try:
                read[field["name"]] = READ[field["kind"]](text)
            except Exception as error:  # noqa: BLE001 - whatever was typed, say which field
                raise ValueError(f"{field['label']}: cannot read {text!r} ({error})") from None
        elif not field.get("optional"):
            raise ValueError(f"{field['label']}: give a value")
    name = rule["name"]
    if name in ("concatenate", "stack"):
        return [[read["a"], read["b"]]], {"axis": read["axis"]}
    if name == "reduce_shape":
        keywords = {"keepdims": True} if read["keepdims"] else {}
        return [read["name"], read["a"], *([read["axis"]] if "axis" in read else [])], keywords
    return [read[field["name"]] for field in rule["fields"] if field["name"] in read], {}


def _text(value: Any) -> str:
    return sr.fmt_shape(value) if isinstance(value, tuple) else str(value)


def _answer(outcome: Any) -> dict[str, Any]:
    if isinstance(outcome, sr.Known):
        return {"kind": "known", "value": _text(outcome.value)}
    if isinstance(outcome, sr.Refused):
        refusal = outcome.refusal
        return {"kind": "refused", "raises": refusal.raises, "refusal": refusal.kind, "message": refusal.message}
    answer: dict[str, Any] = {"kind": "unknown", "reason": outcome.reason}
    if outcome.likely is not None:
        answer["likely"] = _answer(outcome.likely)
    cases = getattr(outcome, "cases", None)
    if cases is not None:
        answer["guard"] = str(cases.valid)
    return answer


def _ask_library(library: Any, rule: dict[str, Any], args: list[Any], keywords: dict[str, Any]) -> dict[str, Any]:
    try:
        answer = _answer(getattr(library, rule["name"])(*args, **keywords))
    except Exception as error:  # noqa: BLE001 - the widget shows what the call raised
        return {"kind": "error", "message": f"{type(error).__name__}: {error}"}
    if answer["kind"] != "known" and rule["name"] in REPAIRED:
        operands = args[0] if rule["name"] in ("concatenate", "stack") else args
        more = {name: keywords[name] for name in ("axis", "facts") if name in keywords}
        try:
            found = library.repairs(rule["name"], operands, **more)
        except Exception:  # noqa: BLE001 - no repairs is an answer too
            found = ()
        answer["repairs"] = [{"edit": str(repair), "result": sr.fmt_shape(repair.result)} for repair in found[:4]]
    return answer


def ask(request: str) -> str:
    """Ask one rule of NumPy, JAX, torch and MLX: `{"rule": name, "values": {field: text}, "facts": text}`."""
    asked = json.loads(request)
    rule = next(rule for rule in RULES if rule["name"] == asked["rule"])
    try:
        args, keywords = _arguments(rule, asked.get("values", {}))
        shown = [_show(arg) for arg in args] + [f"{name}={_show(value)}" for name, value in keywords.items()]
        if rule["facts"] and asked.get("facts", "").strip():
            keywords["facts"], facts = _facts(asked["facts"])
            shown.append(f"facts={facts}")
    except ValueError as error:
        return json.dumps({"error": str(error)})
    call = f"{rule['name']}({', '.join(shown)})"
    answers = [
        {"library": name, "written": f"{written}.{call}", **_ask_library(library(), rule, args, keywords)}
        for name, written, library in LIBRARIES
    ]
    return json.dumps({"call": f"sr.{call}", "answers": answers})


def widget() -> dict[str, Any]:
    """What the widget shows before Python has loaded: the rules, the presets and their answers."""
    asked = [{"rule": p["rule"], "values": p["values"], "facts": p.get("facts", "")} for p in PRESETS]
    for rule in RULES:
        asked.append({"rule": rule["name"], "values": {f["name"]: f["default"] for f in rule["fields"]}, "facts": ""})
    return {
        "rules": RULES,
        "presets": PRESETS,
        "answers": [{"asked": each, "answer": json.loads(ask(json.dumps(each)))} for each in asked],
    }


def compare() -> list[dict[str, Any]]:
    """Each call of `COMPARE` answered by the four libraries."""
    rows = []
    for call in COMPARE:
        answers = [_answer(eval(call, {"sr": library()})) for _, _, library in LIBRARIES]
        rows.append({"call": call, "answers": answers})
    return rows
