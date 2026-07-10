from segrag.captioning.semantic_harness import fallback_semantics, parse_semantic_response, semantic_tags


def test_image_semantic_json_is_normalized():
    raw = '''```json
{"scene_summary":"blue dashboard with a save button","objects":["dashboard","button"],"colors":"blue, white","tags":["admin"]}
```'''
    result = parse_semantic_response(raw, "image")
    assert result.valid
    assert result.data["scene_summary"] == "blue dashboard with a save button"
    assert result.data["main_objects"] == ["dashboard", "button"]
    assert result.data["colors"] == ["blue", "white"]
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
