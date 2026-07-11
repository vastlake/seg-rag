"""Validation harness for Qwen semantic annotation responses.

The model is asked for JSON, but generation is not treated as a database
contract. This module extracts a JSON object, normalizes it to a stable
schema, and records whether the response was valid or had to fall back.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

SCHEMA_VERSION = "semantic-v1"
_MAX_TEXT = 600
_MAX_LIST_ITEMS = 20


@dataclass(frozen=True)
class SemanticParseResult:
    prose: str
    data: dict[str, Any]
    valid: bool
    error: str | None = None


def parse_semantic_response(raw: str, kind: str) -> SemanticParseResult:
    """Extract and validate one image or region semantic response.

    No lossy repair is attempted: malformed JSON causes a retry by the
    caller. Normalization only applies after ``json.loads`` succeeds.
    """
    candidate, prose = _extract_json(raw)
    if not candidate:
        return SemanticParseResult(raw.strip(), {}, False, "json_not_found")
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return SemanticParseResult(prose or raw.strip(), {}, False, f"invalid_json:{exc.msg}")
    if not isinstance(payload, dict):
        return SemanticParseResult(prose or raw.strip(), {}, False, "json_not_object")

    normalized = _normalize_image(payload) if kind == "image" else _normalize_region(payload)
    required = "scene_summary" if kind == "image" else "caption"
    if not normalized[required]:
        return SemanticParseResult(prose or raw.strip(), normalized, False, f"missing_{required}")
    return SemanticParseResult(prose, normalized, True)


def fallback_semantics(caption: str, tags: list[str], kind: str) -> dict[str, Any]:
    """Return a schema-shaped record when both model attempts are unusable."""
    normalized_tags = _as_list(tags)
    if kind == "image":
        return {
            "schema_version": SCHEMA_VERSION,
            "scene_summary": _clean_text(caption),
            "main_objects": normalized_tags,
            "visual_elements": [],
            "style": [],
            "colors": [],
            "layout": "",
            "ocr_text": [],
            "possible_usages": [],
            "tags": normalized_tags,
            "category": "other",
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "caption": _clean_text(caption),
        "object_name": "",
        "region_role": "",
        "attributes": [],
        "colors": [],
        "possible_usages": [],
        "tags": normalized_tags,
        "category": "other",
    }


def semantic_tags(data: dict[str, Any]) -> list[str]:
    """Produce a compact deduplicated tag list for existing callers."""
    values: list[str] = []
    for key in ("tags", "main_objects", "visual_elements", "colors", "style", "possible_usages"):
        values.extend(_as_list(data.get(key)))
    for key in ("category", "object_name", "region_role"):
        value = _clean_text(data.get(key))
        if not value:
            continue
        if value.startswith("[") and value.endswith("]"):
            # object_name may be a Python list literal when Qwen outputs an array
            for item in value[1:-1].split(","):
                item = item.strip().strip("'\"")
                if item:
                    values.append(item)
        else:
            values.append(value)
    return _dedupe(values)[:_MAX_LIST_ITEMS]


def _normalize_image(payload: dict[str, Any]) -> dict[str, Any]:
    data = {
        "schema_version": SCHEMA_VERSION,
        "scene_summary": _clean_text(payload.get("scene_summary") or payload.get("caption") or payload.get("description")),
        "main_objects": _as_list(payload.get("main_objects") or payload.get("objects")),
        "visual_elements": _as_list(payload.get("visual_elements") or payload.get("elements")),
        "style": _as_list(payload.get("style") or payload.get("styles")),
        "colors": _as_list(payload.get("colors") or payload.get("color")),
        "layout": _clean_text(payload.get("layout") or payload.get("composition")),
        "ocr_text": _as_list(payload.get("ocr_text") or payload.get("text")),
        "possible_usages": _as_list(payload.get("possible_usages") or payload.get("usage")),
        "tags": _as_list(payload.get("tags")),
        "category": _clean_text(payload.get("category")) or "other",
    }
    data["tags"] = _dedupe([*data["tags"], *data["main_objects"], *data["visual_elements"], *data["colors"]])
    return data


def _normalize_region(payload: dict[str, Any]) -> dict[str, Any]:
    data = {
        "schema_version": SCHEMA_VERSION,
        "caption": _clean_text(payload.get("caption") or payload.get("region_summary") or payload.get("description")),
        "object_name": _clean_text(payload.get("object_name") or payload.get("object")),
        "region_role": _clean_text(payload.get("region_role") or payload.get("role")),
        "attributes": _as_list(payload.get("attributes")),
        "colors": _as_list(payload.get("colors") or payload.get("color")),
        "possible_usages": _as_list(payload.get("possible_usages") or payload.get("usage")),
        "tags": _as_list(payload.get("tags")),
        "category": _clean_text(payload.get("category")) or "other",
    }
    if not data["caption"] and data["object_name"]:
        data["caption"] = data["object_name"]
    _obj_items = [data["object_name"]]
    if isinstance(data["object_name"], str) and data["object_name"].startswith("[") and data["object_name"].endswith("]"):
        _obj_items = [x.strip().strip("'\"") for x in data["object_name"][1:-1].split(",") if x.strip()]
    data["tags"] = _dedupe([*data["tags"], *_obj_items, *data["attributes"], *data["colors"]])
    return data


def _extract_json(raw: str) -> tuple[str | None, str]:
    text = (raw or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced.group(1), (text[:fenced.start()] + text[fenced.end():]).strip()

    start = text.find("{")
    if start < 0:
        return None, text
    depth = 0
    quoted = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1], (text[:start] + text[index + 1:]).strip()
    return None, text


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        values = re.split(r"[,?;?\n]", value)
    elif isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = [value]
    return _dedupe(_clean_text(item) for item in values)[:_MAX_LIST_ITEMS]


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text[:_MAX_TEXT]


def _dedupe(values) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        clean = _clean_text(value)
        key = clean.casefold()
        if clean and key not in seen:
            seen.add(key)
            out.append(clean)
    return out
