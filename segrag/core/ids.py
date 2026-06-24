"""ULID-based ID generation for images, regions, queries, and tasks."""

from __future__ import annotations

from ulid import ULID

_PREFIX = {
    "image": "img",
    "region": "reg",
    "query": "qry",
    "task": "tsk",
}


def new_id(kind: str) -> str:
    """Generate a sortable, unique ID with a short prefix.

    Examples
    --------
    >>> new_id("image")  # doctest: +SKIP
    'img_01HZ...'
    """
    if kind not in _PREFIX:
        raise ValueError(f"unknown id kind: {kind}; expected one of {list(_PREFIX)}")
    return f"{_PREFIX[kind]}_{ULID()}"


def is_id(value: str, kind: str | None = None) -> bool:
    """Lightweight check that a string looks like one of our IDs."""
    if not isinstance(value, str) or "_" not in value:
        return False
    prefix, _, _ = value.partition("_")
    if kind is None:
        return prefix in _PREFIX.values()
    return prefix == _PREFIX.get(kind)
