from open_taxonomy import ROOT_ID, build_open_layout, object_name, shelf


def _item(instance_id, category, display):
    return {
        "instance_id": instance_id,
        "attributes": {"category": category},
        "object_name_hint": category,
        "display_name_zh": display,
        "category_path": [],
    }


def test_open_tree_preserves_clusters_and_normalizes_cup_synonyms():
    layout = {
        "nodes": [{"id": ROOT_ID, "parent_id": None}],
        "clusters": [
            {"id": "cup_red", "node_id": "old.a", "member_ids": ["a"], "origin": "manual"},
            {"id": "cup_blue", "node_id": "old.b", "member_ids": ["b"], "origin": "attribute_clip"},
        ],
        "trash_instance_ids": ["trash-id"],
    }
    result = build_open_layout(layout, {
        "a": _item("a", "cup", "红色杯子"),
        "b": _item("b", "mug", "蓝色马克杯"),
    })
    assert [c["id"] for c in result["clusters"]] == ["cup_red", "cup_blue"]
    assert [c["member_ids"] for c in result["clusters"]] == [["a"], ["b"]]
    assert result["trash_instance_ids"] == ["trash-id"]
    assert result["clusters"][0]["node_id"] == result["clusters"][1]["node_id"]
    leaf = next(n for n in result["nodes"] if n["id"] == result["clusters"][0]["node_id"])
    assert leaf["label_zh"] == "杯子"


def test_manual_placeholder_uses_glm_name_and_unknown_has_fallback():
    layout = {
        "nodes": [],
        "clusters": [
            {"id": "manual", "node_id": "old", "member_ids": ["a"], "origin": "manual"},
            {"id": "unknown", "node_id": "old", "member_ids": ["b"], "origin": "manual"},
        ],
        "trash_instance_ids": [],
    }
    result = build_open_layout(layout, {
        "a": _item("a", "manual_box", "箱扣搭扣"),
        "b": _item("b", "object", ""),
    })
    nodes = {n["id"]: n for n in result["nodes"]}
    assert nodes[result["clusters"][0]["node_id"]]["label_zh"] == "箱扣搭扣"
    assert nodes[result["clusters"][1]["node_id"]]["label_zh"] == "待核对物体"


def test_socket_does_not_match_sock_rule():
    item = _item("socket", "socket", "插座")
    canonical, label = object_name(item)
    assert shelf(item, canonical, label) != ("衣物与穿戴", "鞋袜")


def test_wordnet_person_sense_cannot_turn_poster_into_human():
    item = _item("poster", "poster", "海报")
    item["category_path"] = [{"id": "person.n.01", "label": "person", "label_zh": "人"}]
    canonical, label = object_name(item)
    assert shelf(item, canonical, label) == ("书籍文档与平面物", "图片与标牌")


def test_specific_fruit_is_nested_below_fruit_concept():
    layout = {
        "nodes": [],
        "clusters": [
            {"id": "fruit", "node_id": "old", "member_ids": ["a"], "origin": "manual"},
            {"id": "lemon", "node_id": "old", "member_ids": ["b"], "origin": "manual"},
        ],
        "trash_instance_ids": [],
    }
    result = build_open_layout(layout, {
        "a": _item("a", "fruit", "水果"),
        "b": _item("b", "lemon", "柠檬"),
    })
    nodes = {node["id"]: node for node in result["nodes"]}
    fruit_node = nodes[result["clusters"][0]["node_id"]]
    lemon_node = nodes[result["clusters"][1]["node_id"]]
    assert fruit_node["label_zh"] == "水果"
    assert lemon_node["label_zh"] == "柠檬"
    assert lemon_node["parent_id"] == fruit_node["id"]
