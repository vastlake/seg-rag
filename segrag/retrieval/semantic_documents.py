"""Canonical text documents used by both dense and lexical retrieval."""

from __future__ import annotations

from typing import Any


def build_image_search_document(
    *,
    caption: str | None,
    attributes: dict[str, Any] | None,
    tags: list[str] | None,
    source: str | None,
    user_tags: list[str] | None,
) -> str:
    attrs = attributes or {}
    return _document(
        {
            "asset_type": "image",
            "summary": caption or attrs.get("scene_summary"),
            "objects": attrs.get("main_objects"),
            "visual_elements": attrs.get("visual_elements"),
            "style": attrs.get("style"),
            "colors": attrs.get("colors"),
            "layout": attrs.get("layout"),
            "ocr_text": attrs.get("ocr_text"),
            "possible_usages": attrs.get("possible_usages"),
            "category": attrs.get("category"),
            "model_tags": tags or attrs.get("tags"),
            "user_tags": user_tags,
            "source": source,
        }
    )


def build_region_search_document(
    *,
    caption: str | None,
    attributes: dict[str, Any] | None,
    tags: list[str] | None,
    category: str | None,
    position: str | None,
    image_context: str | None,
    source: str | None,
    user_tags: list[str] | None,
) -> str:
    attrs = attributes or {}
    return _document(
        {
            "asset_type": "region",
            "caption": caption or attrs.get("caption"),
            "object": attrs.get("object_name"),
            "region_role": attrs.get("region_role"),
            "attributes": attrs.get("attributes"),
            "colors": attrs.get("colors"),
            "possible_usages": attrs.get("possible_usages"),
            "category": category or attrs.get("category"),
            "position": position,
            "model_tags": tags or attrs.get("tags"),
            "image_context": image_context,
            "user_tags": user_tags,
            "source": source,
        }
    )


def metadata_terms(attributes: dict[str, Any] | None) -> dict[str, str]:
    attrs = attributes or {}
    return {
        "category": _scalar(attrs.get("category")),
        "colors": ",".join(_values(attrs.get("colors"))),
        "usages": ",".join(_values(attrs.get("possible_usages"))),
        "objects": ",".join(_values(attrs.get("main_objects") or attrs.get("object_name"))),
    }


def _document(fields: dict[str, Any]) -> str:
    lines: list[str] = []
    for key, value in fields.items():
        values = _values(value)
        if values:
            lines.append(f"{key}: {', '.join(values)}")
    return "\n".join(lines)


def _values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        candidates = [value]
    elif isinstance(value, (list, tuple, set)):
        candidates = value
    else:
        candidates = [value]
    out: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        text = " ".join(str(item).split()).strip()
        if text and text.casefold() not in seen:
            seen.add(text.casefold())
            out.append(text)
    return out


def _scalar(value: Any) -> str:
    values = _values(value)
    return values[0] if values else ""
