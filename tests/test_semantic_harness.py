from segrag.captioning.semantic_harness import fallback_semantics, parse_semantic_response, semantic_tags


def test_image_semantic_json_is_normalized():
    # The simplified prompt schema (v1) only requests scene_summary,
    # main_objects, and tags.  ``colors`` is no longer extracted from
    # the model output — the normalizer initializes it as an empty list.
    raw = '''```json
{"scene_summary":"blue dashboard with a save button","objects":["dashboard","button"],"tags":["admin"]}
```'''
    result = parse_semantic_response(raw, "image")
    assert result.valid
    assert result.data["scene_summary"] == "blue dashboard with a save button"
    assert result.data["main_objects"] == ["dashboard", "button"]
    assert result.data["colors"] == []  # simplified schema no longer parses colors
    assert "dashboard" in semantic_tags(result.data)


def test_invalid_semantic_json_requires_retry_or_fallback():
    result = parse_semantic_response("{scene_summary: missing quotes}", "image")
    assert not result.valid
    fallback = fallback_semantics("fallback scene", ["blue", "button"], "image")
    assert fallback["scene_summary"] == "fallback scene"
    assert fallback["tags"] == ["blue", "button"]


def test_region_object_name_can_supply_caption():
    result = parse_semantic_response('{"object_name":"logo", "tags":["brand"]}', "region")
    assert result.valid
    assert result.data["caption"] == "logo"
