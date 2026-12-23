from bddl.object_taxonomy import ObjectTaxonomy

from behavior_taxonomy import build_behavior_layout


def _item(instance_id, category, stored_synset):
    return {
        "instance_id": instance_id,
        "object_name_hint": category,
        "attributes": {"category": category},
        "category_synset": stored_synset,
        "category_path": [
            {"id": "entity.n.01", "label": "entity"},
            {"id": "physical_entity.n.01", "label": "physical entity"},
            {"id": "object.n.01", "label": "object"},
            {"id": stored_synset, "label": category},
        ],
    }


def test_behavior_rejects_wrong_router_sense_and_preserves_cluster():
    old = {
        "clusters": [{
            "id": "cluster-router", "node_id": "router.n.01",
            "member_ids": ["router"], "origin": "manual",
        }],
        "trash_instance_ids": ["trash"],
    }
    attributes = {"router": _item("router", "router", "router.n.01")}

    new = build_behavior_layout(old, attributes, ObjectTaxonomy())

    assert new["taxonomy"] == "behavior-1k-bddl-3.6"
    assert new["clusters"] == [{
        "id": "cluster-router", "node_id": "router.n.02",
        "member_ids": ["router"], "origin": "manual",
    }]
    assert new["trash_instance_ids"] == ["trash"]


def test_behavior_visible_tree_has_only_object_and_matter_roots():
    old = {
        "clusters": [
            {"id": "cup", "node_id": "old", "member_ids": ["cup"]},
            {"id": "cake", "node_id": "old", "member_ids": ["cake"]},
        ],
        "trash_instance_ids": [],
    }
    attributes = {
        "cup": _item("cup", "cup", "cup.n.01"),
        "cake": _item("cake", "cake", "cake.n.01"),
    }

    new = build_behavior_layout(old, attributes, ObjectTaxonomy())
    nodes = {node["id"]: node for node in new["nodes"]}
    children = {
        node["id"] for node in new["nodes"]
        if node.get("parent_id") == "behavior.visible_entity"
    }

    assert children == {"object.n.01", "matter.n.03"}
    assert "abstraction.n.06" not in nodes
    assert "causal_agent.n.01" not in nodes
    assert next(c for c in new["clusters"] if c["id"] == "cake")["node_id"] == "cake.n.03"
