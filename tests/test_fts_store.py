from segrag.indexing.fts_store import SQLiteFTSStore


def test_fts_upsert_search_filter_and_delete(tmp_path):
    store = SQLiteFTSStore(tmp_path / "semantic.sqlite3")
    store.upsert(
        "region_text",
        ["reg_blue", "reg_red"],
        ["asset_type: region\nobject: button\ncolors: blue\ntags: blue, button", "asset_type: region\nobject: button\ncolors: red\ntags: red, button"],
        [
            {"image_id": "img_1", "region_id": "reg_blue", "source": "design-system", "tags": "blue,button"},
            {"image_id": "img_2", "region_id": "reg_red", "source": "marketing", "tags": "red,button"},
        ],
    )
    hits = store.search("region_text", "blue", 10)
    assert [hit.id for hit in hits] == ["reg_blue"]
    filtered = store.search("region_text", "button", 10, filters={"source": "marketing"})
    assert [hit.id for hit in filtered] == ["reg_red"]
    store.delete("region_text", ["reg_blue"])
    assert store.count("region_text") == 1
