import numpy as np
from PIL import Image

import stage3_attribute as stage3
import dedup_tree
import viewer


def test_category_translations_are_stable_and_homonyms_are_distinct():
    nodes = [
        {"id": "knife.n.01", "label": "knife", "definition": "cutting tool"},
        {"id": "knife.n.02", "label": "knife", "definition": "weapon"},
    ]
    items = {
        "a": {"category_path": [{
            "id": "knife.n.01", "label_zh": "刀", "definition_zh": "用于切割的工具",
        }]},
        "b": {"category_path": [{
            "id": "knife.n.01", "label_zh": "刀具", "definition_zh": "用于切割的工具",
        }]},
        "c": {"category_path": [{
            "id": "knife.n.01", "label_zh": "刀", "definition_zh": "用于切割的工具",
        }]},
        "d": {"category_path": [{
            "id": "knife.n.02", "label_zh": "刀", "definition_zh": "带刀刃的武器",
        }]},
    }

    localized = viewer._localized_category_nodes(nodes, items)

    assert localized[0]["label_zh"] == "切割刀具"
    assert localized[1]["label_zh"] == "刀类武器"
    assert localized[0]["label_zh"] != localized[1]["label_zh"]
    assert "切割" in localized[0]["definition_zh"]
    assert "武器" in localized[1]["definition_zh"]


def test_abstract_wordnet_labels_are_presented_in_plain_chinese():
    nodes = [
        {"id": "moon.n.02", "label_zh": "似月之物", "definition_zh": "旧翻译"},
        {"id": "curio.n.01", "label_zh": "珍品", "definition_zh": "旧翻译"},
        {"id": "remains.n.01", "label_zh": "遗留物", "definition_zh": "旧翻译"},
        {"id": "location.n.01", "label_zh": "位置", "definition_zh": "旧翻译"},
    ]

    localized = viewer._localized_category_nodes(nodes, {})

    assert [node["label_zh"] for node in localized] == [
        "月亮形物体", "特殊小物件", "剩余或闲置物品", "物体所在范围",
    ]
    assert all(node["definition_zh"] != "旧翻译" for node in localized)


def test_curated_reviewer_labels_are_complete_unambiguous_and_plain():
    labels = [label for label, _definition in viewer.WORDNET_FRIENDLY_ZH.values()]

    assert all(label.strip() and "/" not in label for label in labels)
    assert len(labels) == len(set(labels))


def test_full_frame_review_keeps_normal_background_brightness(tmp_path):
    frame = np.full((20, 20, 3), 200, dtype=np.uint8)
    crop = frame[5:15, 5:15]
    mask = np.ones((10, 10), dtype=np.uint8) * 255
    frame_path = tmp_path / "frame.png"
    crop_path = tmp_path / "crop.png"
    mask_path = tmp_path / "mask.png"
    Image.fromarray(frame).save(frame_path)
    Image.fromarray(crop).save(crop_path)
    Image.fromarray(mask).save(mask_path)
    instance = {
        "scene_frame_path": str(frame_path),
        "context_path": str(crop_path),
        "context_mask_path": str(mask_path),
        "context_bbox": [5, 5, 15, 15],
    }

    review = np.asarray(stage3.build_highlighted_scene_context(instance, full_frame=True))
    model_context = np.asarray(stage3.build_highlighted_scene_context(instance))

    assert review[0, 0].tolist() == [200, 200, 200]
    assert model_context[0, 0].max() < 100


def test_visible_root_collapses_entity_levels_and_keeps_allowed_branch():
    item = {"category_path": [
        {"id": "entity.n.01", "label": "entity", "definition": "entity"},
        {"id": "physical_entity.n.01", "label": "physical entity", "definition": "physical"},
        {"id": "object.n.01", "label": "object", "definition": "visible"},
        {"id": "container.n.01", "label": "container", "definition": "holds things"},
    ]}

    path = dedup_tree.category_path(item)

    assert [node["id"] for node in path] == [
        "entity.n.01", "physical_entity.n.01", "object.n.01", "container.n.01"
    ]
    assert path[0]["label_zh"] == "实体"

    localized = viewer._localized_category_nodes(path, {
        "a": {"category_path": [{
            "id": "entity.n.01", "label_zh": "物体",
            "definition_zh": "有形且可见的实体",
        }]},
    })
    assert localized[0]["label_zh"] == "实体"


def test_changed_trash_is_preserved_and_forbidden_cluster_moves_to_root():
    previous = {
        "instance_fingerprints": {"kept": "same", "changed": "old", "trash": "old"},
        "nodes": [],
        "clusters": [{
            "id": "manual", "node_id": "process.n.06",
            "member_ids": ["kept", "changed"], "origin": "manual",
        }],
        "trash_instance_ids": ["trash"],
    }
    generated = {
        "instance_fingerprints": {"kept": "same", "changed": "new", "trash": "new"},
        "nodes": [{**dedup_tree.VISIBLE_OBJECT_ROOT, "parent_id": None}],
        "clusters": [{
            "id": "auto", "node_id": "object.n.01",
            "member_ids": ["kept", "changed", "trash"], "origin": "attribute_clip",
        }],
        "trash_instance_ids": [],
    }

    inherited = dedup_tree.inherit_unchanged_adjustments(previous, generated)

    assert inherited["trash_instance_ids"] == ["trash"]
    assert any(
        cluster["node_id"] == "entity.n.01" and cluster["member_ids"] == ["kept"]
        for cluster in inherited["clusters"]
    )
    assert any(
        cluster["origin"] == "attribute_clip" and cluster["member_ids"] == ["changed"]
        for cluster in inherited["clusters"]
    )
