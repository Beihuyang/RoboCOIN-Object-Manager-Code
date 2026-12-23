from wordnet_taxonomy import build_wordnet_layout


def _item(instance_id, leaf_id, leaf_label):
    return {
        "instance_id": instance_id,
        "category_path": [
            {"id": "entity.n.01", "label": "entity"},
            {"id": "physical_entity.n.01", "label": "physical entity"},
            {"id": "object.n.01", "label": "object"},
            {"id": leaf_id, "label": leaf_label, "label_zh": leaf_label},
        ],
        "attributes": {"category": leaf_label},
    }


def test_restores_wordnet_nodes_without_changing_clusters():
    old = {
        "version": 3,
        "taxonomy": "open-name-v1",
        "nodes": [],
        "clusters": [{
            "id": "stable-cluster", "node_id": "open.phone",
            "member_ids": ["one", "two", "three"],
            "origin": "manual", "display_name": "设备甲",
        }],
        "trash_instance_ids": ["trash-one"],
    }
    attributes = {
        "one": _item("one", "router.n.01", "router"),
        "two": _item("two", "router.n.01", "router"),
        "three": _item("three", "telephone.n.01", "telephone"),
    }

    new = build_wordnet_layout(old, attributes)

    assert new["version"] == 4
    assert new["taxonomy"] == "wordnet-visible-physical-v2"
    assert new["trash_instance_ids"] == ["trash-one"]
    assert new["clusters"] == [{
        "id": "stable-cluster", "node_id": "router.n.01",
        "member_ids": ["one", "two", "three"],
        "origin": "manual", "display_name": "设备甲",
    }]
    nodes = {node["id"]: node for node in new["nodes"]}
    assert nodes["entity.n.01"]["parent_id"] is None
    assert nodes["physical_entity.n.01"]["parent_id"] == "entity.n.01"
    assert nodes["object.n.01"]["parent_id"] == "physical_entity.n.01"
    assert nodes["router.n.01"]["parent_id"] == "object.n.01"


def test_missing_attribute_falls_back_to_visible_root():
    old = {
        "clusters": [{
            "id": "orphan", "node_id": "old", "member_ids": ["missing"]
        }],
        "trash_instance_ids": [],
    }

    new = build_wordnet_layout(old, {})

    assert new["clusters"][0]["node_id"] == "entity.n.01"
    assert [node["id"] for node in new["nodes"]] == ["entity.n.01"]
