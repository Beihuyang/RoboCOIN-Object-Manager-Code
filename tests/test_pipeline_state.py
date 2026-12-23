import json
from pathlib import Path

import numpy as np
from PIL import Image

import stage1_track_select
import stage4_dedup
import viewer
import dedup_tree
import run_vlm_library_pipeline as pipeline
from dedup_tree import generate_layout, inherit_unchanged_adjustments, move_instance
from stage4_dedup import items_fingerprint


def test_library_pipeline_runs_whole_tree_review_after_annotation(monkeypatch):
    commands = []
    monkeypatch.setattr(pipeline.sys, "argv", ["pipeline", "--force"])
    monkeypatch.setattr(pipeline, "preserve_existing_tree_fingerprint_baseline", lambda: None)
    monkeypatch.setattr(pipeline, "run_stage", lambda command, *_args: commands.append(command))
    pipeline.main()
    assert [Path(command[1]).name for command in commands] == [
        "stage3_attribute.py", "whole_tree_category_dedup.py"
    ]
    assert "--force" in commands[0]
    assert "--attributes" in commands[-1]


def _item(instance_id: str, category: str, fingerprint: str = "image") -> dict:
    return {
        "instance_id": instance_id,
        "fingerprint": fingerprint,
        "attributes": {
            "category": category,
            "color": "unknown",
            "material": "unknown",
            "shape": "unknown",
            "texture": "unknown",
        },
        "category_path": [
            {"id": "entity.n.01", "label": "entity"},
            {"id": f"category.{category}", "label": category},
        ],
    }


def test_items_fingerprint_changes_with_attributes():
    before = items_fingerprint([_item("one", "cup")])
    after = items_fingerprint([_item("one", "bowl")])
    assert before != after


def test_items_fingerprint_ignores_translation_only_path_fields():
    before = _item("one", "cup")
    before["category_path"] = [{
        "id": "manual.cups", "label": "Cups", "definition": "vessels"
    }]
    after = json.loads(json.dumps(before))
    after["category_path"][0].update({
        "label_zh": "杯具", "definition_zh": "饮用器皿"
    })

    assert items_fingerprint([before]) == items_fingerprint([after])


def test_preview_translations_merge_without_dropping_other_rows(tmp_path, monkeypatch):
    cache = tmp_path / "attributes.jsonl"
    preview = tmp_path / "attributes.preview_1.jsonl"
    cache.write_text("\n".join([
        json.dumps({"instance_id": "one", "display_name_zh": ""}),
        json.dumps({"instance_id": "two", "display_name_zh": "旧名称"}),
    ]) + "\n")
    preview.write_text(json.dumps({
        "instance_id": "one", "display_name_zh": "杯子"
    }) + "\n")
    monkeypatch.setattr(pipeline, "ATTR_CACHE", cache)

    pipeline.merge_preview_translations(preview)

    rows = [json.loads(line) for line in cache.read_text().splitlines()]
    assert rows == [
        {"instance_id": "one", "display_name_zh": "杯子"},
        {"instance_id": "two", "display_name_zh": "旧名称"},
    ]


def test_library_ids_are_zero_based_per_category_and_deterministic():
    cups = [[_item("cup-b", "cup")], [_item("cup-a", "cup")], [_item("cup-c", "cup")]]
    bowls = [[_item("bowl-a", "mixing bowl")]]
    empty = {"version": 1, "next_indices": {}, "objects": {}}
    first, _ = stage4_dedup.assign_persistent_library_ids(cups + bowls, empty)
    second, _ = stage4_dedup.assign_persistent_library_ids(list(reversed(cups + bowls)), empty)

    assert first == second
    assert sorted(object_id for object_id in first.values() if object_id.startswith("cup_")) == [
        "cup_0", "cup_1", "cup_2"
    ]
    assert "mixing_bowl_0" in first.values()


def test_library_id_survives_instance_changes_and_numbers_are_not_reused():
    initial_groups = [[_item("a", "cup")], [_item("b", "cup")]]
    initial, registry = stage4_dedup.assign_persistent_library_ids(
        initial_groups, {"version": 1, "next_indices": {}, "objects": {}}
    )
    id_a = initial["a"]
    id_b = initial["b"]

    changed, registry = stage4_dedup.assign_persistent_library_ids(
        [[_item("a", "cup"), _item("c", "cup")]], registry
    )
    assert changed["a|c"] == id_a
    assert registry["objects"][id_b]["active"] is False

    added, _ = stage4_dedup.assign_persistent_library_ids(
        [[_item("a", "cup"), _item("c", "cup")], [_item("d", "cup")]],
        registry,
    )
    assert added["a|c"] == id_a
    assert added["d"] == "cup_2"


def test_library_id_does_not_change_when_category_changes():
    initial, registry = stage4_dedup.assign_persistent_library_ids(
        [[_item("a", "cup")]],
        {"version": 1, "next_indices": {}, "objects": {}},
    )
    changed, _ = stage4_dedup.assign_persistent_library_ids(
        [[_item("a", "mug")]], registry
    )
    assert changed["a"] == initial["a"] == "cup_0"


def test_category_override_drops_stale_wordnet_path(tmp_path, monkeypatch):
    image_path = tmp_path / "best.jpg"
    Image.new("RGB", (4, 4), "white").save(image_path)
    cache_path = tmp_path / "attributes.jsonl"
    cache_path.write_text(json.dumps({
        **_item("one", "cup"),
        "tracker_backend": "sam3",
        "best_quality_path": str(image_path),
        "library_eligible": True,
        "category_synset": "cup.n.01",
        "wordnet_warning": {"reason": "old"},
    }) + "\n")
    overrides_path = tmp_path / "overrides.json"
    overrides_path.write_text(json.dumps({"one": {"category": "bowl"}}))
    monkeypatch.setattr(stage4_dedup, "ATTR_CACHE", cache_path)
    monkeypatch.setattr(stage4_dedup, "OVERRIDES_PATH", overrides_path)

    item = stage4_dedup.load_attributes()[0]
    assert item["attributes"]["category"] == "bowl"
    assert "category_path" not in item
    assert "category_synset" not in item
    assert "wordnet_warning" not in item


def test_structured_reviewer_override_keeps_english_values_and_chinese_labels(
    tmp_path, monkeypatch
):
    image_path = tmp_path / "best.jpg"
    Image.new("RGB", (4, 4), "white").save(image_path)
    cache_path = tmp_path / "attributes.jsonl"
    cache_path.write_text(json.dumps({
        **_item("one", "cup"),
        "tracker_backend": "sam3",
        "best_quality_path": str(image_path),
        "library_eligible": True,
        "attribute_paths": {"color": [{"id": "color.red"}]},
    }) + "\n")
    overrides_path = tmp_path / "overrides.json"
    overrides_path.write_text(json.dumps({"one": {
        "display_name_zh": "水杯",
        "attributes": {"color": "blue"},
        "attributes_zh": {"color": "蓝色"},
    }}, ensure_ascii=False))
    monkeypatch.setattr(stage4_dedup, "ATTR_CACHE", cache_path)
    monkeypatch.setattr(stage4_dedup, "OVERRIDES_PATH", overrides_path)

    item = stage4_dedup.load_attributes()[0]
    assert item["display_name_zh"] == "水杯"
    assert item["attributes"]["color"] == "blue"
    assert item["attributes_zh"]["color"] == "蓝色"
    assert "color" not in item["attribute_paths"]


def test_changed_instance_does_not_inherit_old_category_placement():
    old_item = _item("one", "cup")
    previous = generate_layout([old_item])
    previous["clusters"][0]["node_id"] = "category.manual"
    previous["nodes"].append({
        "id": "category.manual", "label": "manual", "parent_id": "entity.n.01"
    })
    previous["instance_fingerprints"].pop("one")

    generated = generate_layout([_item("one", "bowl")])
    inherited = inherit_unchanged_adjustments(previous, generated)
    cluster = next(c for c in inherited["clusters"] if "one" in c["member_ids"])
    assert cluster["node_id"] != "category.manual"
    assert any(node["id"] == cluster["node_id"] for node in inherited["nodes"])


def test_move_trashed_object_back_to_root_creates_manual_cluster():
    layout = {
        "nodes": [{"id": "entity.n.01", "label": "entity", "parent_id": None}],
        "clusters": [],
        "trash_instance_ids": ["one"],
    }

    move_instance(layout, "one", None, "entity.n.01")

    assert layout["trash_instance_ids"] == []
    assert len(layout["clusters"]) == 1
    assert layout["clusters"][0]["node_id"] == "entity.n.01"
    assert layout["clusters"][0]["member_ids"] == ["one"]
    assert layout["clusters"][0]["origin"] == "manual"


def test_tree_move_saves_immediately_without_blocking_on_library_rebuild(monkeypatch):
    layout = {
        "nodes": [
            {"id": "root", "parent_id": None},
            {"id": "cups", "parent_id": "root"},
        ],
        "clusters": [{
            "id": "source", "node_id": "root",
            "member_ids": ["cup-a"], "origin": "attribute_clip",
        }],
        "trash_instance_ids": [],
    }
    saved = []
    scheduled = []
    monkeypatch.setattr(viewer, "_ensure_dedup_tree_layout", lambda: layout)
    monkeypatch.setattr(viewer, "load_dedup_tree_layout", lambda: saved[-1] if saved else layout)
    monkeypatch.setattr(viewer, "save_dedup_tree_layout", lambda value: saved.append(value))
    monkeypatch.setattr(viewer, "_schedule_library_sync", lambda value: scheduled.append(value) or 7)
    monkeypatch.setattr(
        viewer, "rebuild_library_from_tree",
        lambda _value: (_ for _ in ()).throw(AssertionError("blocking rebuild called")),
    )

    result = viewer.move_dedup_tree_object(viewer.DedupTreeMove(
        instance_id="cup-a", target_node_id="cups",
    ))

    assert result["ok"] is True
    assert result["node_id"] == "cups"
    assert result["library_sync_revision"] == 7
    assert saved and scheduled
    assert saved[0] is scheduled[0]
    destination = next(c for c in saved[0]["clusters"] if c["id"] == result["cluster_id"])
    assert destination["member_ids"] == ["cup-a"]


def test_manual_node_and_cluster_names_are_saved_without_changing_members(monkeypatch):
    layout = {
        "nodes": [{"id": "root", "label": "root", "label_zh": "根", "parent_id": None}],
        "clusters": [{"id": "cluster-a", "node_id": "root", "member_ids": ["a"], "origin": "manual"}],
        "trash_instance_ids": [],
    }
    saved = []
    monkeypatch.setattr(viewer, "_assert_no_model_job", lambda: None)
    monkeypatch.setattr(viewer, "_ensure_dedup_tree_layout", lambda: saved[-1] if saved else layout)
    monkeypatch.setattr(viewer, "load_dedup_tree_layout", lambda: saved[-1] if saved else layout)
    monkeypatch.setattr(viewer, "save_dedup_tree_layout", lambda value: saved.append(value))
    monkeypatch.setattr(viewer, "_dedup_tree_payload", lambda value: value)
    monkeypatch.setattr(viewer, "_schedule_library_sync", lambda value: 9)

    created = viewer.create_dedup_tree_node(
        viewer.DedupTreeCreateNode(parent_id="root", name="  新类别  ")
    )
    child_id = created["node_id"]
    assert next(n for n in saved[-1]["nodes"] if n["id"] == child_id)["label_zh"] == "新类别"

    viewer.rename_dedup_tree_node(
        viewer.DedupTreeRenameNode(node_id=child_id, name="修改后的类别")
    )
    assert next(n for n in saved[-1]["nodes"] if n["id"] == child_id)["label_zh"] == "修改后的类别"

    viewer.rename_dedup_tree_cluster(
        viewer.DedupTreeRenameCluster(cluster_id="cluster-a", name="红色杯子组")
    )
    cluster = saved[-1]["clusters"][0]
    assert cluster["display_name"] == "红色杯子组"
    assert cluster["member_ids"] == ["a"]

    grandchild = {
        "id": "grandchild", "label": "child", "label_zh": "孙节点",
        "parent_id": child_id,
    }
    saved[-1]["nodes"].append(grandchild)
    saved[-1]["clusters"][0]["node_id"] = child_id
    deleted = viewer.delete_dedup_tree_node(
        viewer.DedupTreeDeleteNode(node_id=child_id)
    )
    assert deleted["parent_id"] == "root"
    assert deleted["moved_children"] == 1
    assert deleted["moved_clusters"] == 1
    assert all(n["id"] != child_id for n in saved[-1]["nodes"])
    assert next(n for n in saved[-1]["nodes"] if n["id"] == "grandchild")["parent_id"] == "root"
    assert saved[-1]["clusters"][0]["node_id"] == "root"
    assert saved[-1]["clusters"][0]["member_ids"] == ["a"]


def test_initial_cluster_name_uses_glm_name_color_and_material():
    members = [{
        "display_name_zh": "杯子",
        "attributes_zh": {"color": "红色", "material": "陶瓷"},
    }]
    assert viewer._initial_cluster_name(members) == "红色 · 陶瓷 · 杯子"
    assert viewer._initial_cluster_name([], "水果") == "水果"


def test_library_attribute_chinese_fallbacks_do_not_collapse_to_pending():
    old_entry = {
        "attributes": {
            "category": "bottle", "color": "bright red", "size": "",
            "material": "rigid plastic", "shape": "bottle-like",
            "texture": "smooth glossy",
        },
        "tree_category_path_zh": ["全部物体", "杯瓶类", "瓶子"],
    }
    translated = viewer._chinese_attributes(old_entry)
    assert translated == {
        "category": "瓶子", "color": "亮红色", "size": "未标注",
        "material": "硬质塑料", "shape": "瓶状", "texture": "光滑有光泽",
    }
    assert viewer._category_filter_label("bottle") == "瓶子"
    assert viewer._category_filter_label("unmapped example") == "待翻译：unmapped example"

    legacy_entry = {
        "attributes": {
            "category": "unmapped example", "color": "red", "size": "",
            "material": "plastic", "shape": "cuboid", "texture": "smooth",
        },
        "source_instances": [{
            "display_name_zh": "中文旧名称",
            "attributes_zh": {"color": "朱红色", "material": "塑料"},
        }],
    }
    legacy = viewer._chinese_attributes(legacy_entry)
    assert legacy["category"] == "中文旧名称"
    assert legacy["color"] == "朱红色"
    assert viewer._category_filter_labels([legacy_entry])["unmapped example"] == "中文旧名称"


def test_tree_cluster_name_and_path_are_written_to_library(tmp_path, monkeypatch):
    library_dir = tmp_path / "new_library"
    (library_dir / "cup_0").mkdir(parents=True)
    monkeypatch.setattr(dedup_tree, "LIBRARY_DIR", library_dir)
    image=tmp_path/'source.jpg';Image.new('RGB',(12,12),'red').save(image)
    item=_item('a','cup')|{'canonical_source':str(image),'best_quality_path':str(image),
         'tracker_backend':'sam3','session_key':'test','object_id':0,'display_name_zh':'杯子'}
    monkeypatch.setattr(stage4_dedup,'load_attributes',lambda:[item])
    monkeypatch.setattr(stage4_dedup,'ID_REGISTRY_PATH',tmp_path/'registry.json')
    layout = {
        "nodes": [
            {"id": "root", "label_zh": "全部物体", "parent_id": None},
            {"id": "cup", "label_zh": "杯子", "parent_id": "root"},
        ],
        "clusters": [{
            "id": "cluster-a", "node_id": "cup", "member_ids": ["a"],
            "display_name": "红色陶瓷杯",
        }],
        "trash_instance_ids": [],
    }
    library = dedup_tree.rebuild_library(layout)
    entry = library["cup_0"]
    assert entry["name"] == "cup_0"
    assert entry["display_name_zh"] == "红色陶瓷杯"
    assert entry["tree_cluster_id"] == "cluster-a"
    assert entry["tree_category_path_zh"] == ["全部物体", "杯子"]
    assert json.loads((library_dir / "index.json").read_text())["cup_0"]["name"] == "cup_0"


def test_category_tree_preserves_chinese_display_fields():
    item = _item("one", "cup")
    item["category_path"] = [
        {"id": "entity.n.01", "label": "entity"},
        {"id": "physical_entity.n.01", "label": "physical entity"},
        {"id": "object.n.01", "label": "object"},
        {"id": "cup.n.01", "label": "cup"},
    ]

    generated = generate_layout([item])
    root = next(
        node for node in generated["nodes"]
        if node["id"] == "entity.n.01"
    )
    assert root["label_zh"] == "实体"


def test_tree_merges_exact_attributes_without_clip_and_splits_any_difference():
    first = _item("one", "cup")
    second = _item("two", "cup")
    third = _item("three", "cup")
    third["attributes"]["color"] = "red"

    generated = generate_layout([first, second, third])
    groups = sorted(sorted(cluster["member_ids"]) for cluster in generated["clusters"])

    assert groups == [["one", "two"], ["three"]]
    assert generated["settings"]["dedup_method"] == "same_node_exact_five_attributes"
    assert all(cluster["origin"] == "same_node_exact_attributes"
               for cluster in generated["clusters"])


def test_tracking_revision_guard_keeps_new_edits_dirty(tmp_path, monkeypatch):
    directory = tmp_path / "initial_sam3_sr_2k"
    directory.mkdir()
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps({"revision": 4, "tracker_dirty": True}))
    monkeypatch.setattr(stage1_track_select, "initial_mask_dir", lambda _video: directory)

    assert not stage1_track_select.mark_initial_masks_tracked(Path("video.mp4"), 3)
    assert json.loads(manifest_path.read_text())["tracker_dirty"] is True

    assert stage1_track_select.mark_initial_masks_tracked(Path("video.mp4"), 4)
    saved = json.loads(manifest_path.read_text())
    assert saved["tracker_dirty"] is False
    assert saved["tracked_revision"] == 4


def _review_cache_fixture(tmp_path, monkeypatch, *, selected_index: int = 1047):
    directory = tmp_path / "initial_sam3_sr_2k"
    frame_directory = tmp_path / "first_frame_sr_2k"
    directory.mkdir()
    frame_directory.mkdir()
    frame_path = frame_directory / f"source_{selected_index:06d}.jpg"
    Image.new("RGB", (12, 12), "white").save(frame_path)
    (frame_directory / "extraction.json").write_text(json.dumps({
        "source_frame_index": 0,
    }))
    mask_path = directory / "object_0000.png"
    Image.fromarray(np.full((12, 12), 255, dtype=np.uint8)).save(mask_path)
    (directory / "manifest.json").write_text(json.dumps({
        "frame": str(frame_path),
        "frame_extraction_method": stage1_track_select.FIRST_FRAME_EXTRACTION_METHOD,
        "discovery_cache_version": stage1_track_select.DISCOVERY_CACHE_VERSION,
        "discovery_frame": {"source_frame_index": selected_index},
        "prompt": "object",
        "prompts": ["object"],
        "prompt_strategy": stage1_track_select.PROMPT_STRATEGY,
        "threshold": 0.2,
        "objects": [{
            "object_id": 0,
            "mask": mask_path.name,
            "bbox": [0, 0, 12, 12],
            "score": 0.9,
            "prompt": "object",
            "source_frame_index": selected_index,
        }],
    }))
    monkeypatch.setattr(
        stage1_track_select, "initial_mask_dir", lambda _video: directory
    )
    return frame_path


def test_tracking_accepts_reviewed_nonzero_keyframe(tmp_path, monkeypatch):
    frame_path = _review_cache_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        stage1_track_select,
        "semantic_discovery_prompts",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("tracking must not rebuild or VLM-review prompts")
        ),
    )

    detections = stage1_track_select.load_cached_initial_masks(
        Path("video.mp4"), frame_path, "object", 0.2,
        validate_discovery_settings=False,
    )

    assert detections is not None
    assert len(detections) == 1
    assert detections[0]["source_frame_index"] == 1047


def test_discovery_reuse_still_rejects_extraction_frame_mismatch(
    tmp_path, monkeypatch,
):
    frame_path = _review_cache_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        stage1_track_select,
        "semantic_discovery_prompts",
        lambda *_args, **_kwargs: ["object"],
    )

    assert stage1_track_select.load_cached_initial_masks(
        Path("video.mp4"), frame_path, "object", 0.2,
        validate_discovery_settings=True,
    ) is None


def test_multikeyframe_tracking_uses_independent_states_and_merges_tracks(
    tmp_path, monkeypatch,
):
    import sam3.model.io_utils as io_utils

    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    frame_paths = []
    for index in range(4):
        frame_path = frame_dir / f"frame_{index:06d}.jpg"
        Image.new("RGB", (8, 8), (40 * index, 20, 10)).save(frame_path)
        frame_paths.append(frame_path)
    (frame_dir / "extraction.json").write_text(json.dumps({
        "source_frame_indices": [0, 30, 60, 90],
    }))

    class FakeTracker:
        image_size = 8

        def __init__(self):
            self.states = []
            self.added = []

        def init_state(self, **_kwargs):
            state = {}
            self.states.append(state)
            return state

        def add_new_masks(self, *, inference_state, frame_idx, obj_ids, **_kwargs):
            assert "obj_ids" not in inference_state
            inference_state["frame_idx"] = frame_idx
            inference_state["obj_ids"] = list(obj_ids)
            self.added.append((frame_idx, list(obj_ids)))

        def propagate_in_video_preflight(self, inference_state, **_kwargs):
            assert "obj_ids" in inference_state

        def propagate_in_video(
            self, *, inference_state, start_frame_idx,
            max_frame_num_to_track, **_kwargs,
        ):
            assert start_frame_idx == inference_state["frame_idx"]
            obj_ids = inference_state["obj_ids"]
            for frame_idx in range(
                start_frame_idx, start_frame_idx + max_frame_num_to_track + 1
            ):
                masks = stage1_track_select.torch.ones((len(obj_ids), 1, 8, 8))
                scores = stage1_track_select.torch.full((len(obj_ids),), 2.0)
                yield frame_idx, obj_ids, None, masks, scores

    tracker = FakeTracker()
    monkeypatch.setattr(
        io_utils,
        "load_video_frames",
        lambda **_kwargs: ([object()] * len(frame_paths), 8, 8),
    )
    captured = {}

    def fake_export(
        _video_path, _frame_paths, tracks, packed_masks, *_args, **_kwargs,
    ):
        captured["tracks"] = tracks
        captured["packed_masks"] = packed_masks
        return {"objects": sorted(tracks)}

    monkeypatch.setattr(stage1_track_select, "export_tracks", fake_export)
    mask = np.ones((8, 8), dtype=bool)
    detections = [
        {"object_id": 10, "source_frame_index": 0, "mask": mask,
         "score": 0.9, "prompt": "cup"},
        {"object_id": 20, "source_frame_index": 60, "mask": mask,
         "score": 0.8, "prompt": "bottle"},
    ]
    progress = []

    result = stage1_track_select.process_video_sam31_mask(
        tmp_path / "video.mp4", tracker, frame_paths, detections,
        sample_fps=1.0, output_threshold=0.2,
        progress_callback=lambda current, total: progress.append((current, total)),
    )

    assert result == {"objects": [10, 20]}
    assert len(tracker.states) == 2
    assert tracker.added == [(0, [10]), (2, [20])]
    assert [item.frame_index for item in captured["tracks"][10]] == [0, 1, 2, 3]
    assert [item.frame_index for item in captured["tracks"][20]] == [2, 3]
    assert set(captured["packed_masks"]) == {
        (10, 0), (10, 1), (10, 2), (10, 3), (20, 2), (20, 3),
    }
    assert progress[-1] == (4, 4)


def test_track_export_failure_keeps_previous_directory(tmp_path, monkeypatch):
    output_root = tmp_path / "tracks"
    output_dir = output_root / "session" / "tracker_sam3"
    output_dir.mkdir(parents=True)
    (output_dir / "manifest.json").write_text('{"old": true}')
    frame_path = tmp_path / "frame.jpg"
    Image.new("RGB", (12, 12), "white").save(frame_path)
    mask = np.zeros((12, 12), dtype=bool)
    mask[3:9, 3:9] = True
    candidate = stage1_track_select.FrameCandidate(
        frame_index=0,
        frame_path=str(frame_path),
        mask_area=int(mask.sum()),
        area_ratio=float(mask.mean()),
        sharpness=1.0,
        confidence=1.0,
        touches_boundary=False,
    )
    monkeypatch.setattr(stage1_track_select, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr(stage1_track_select, "video_key", lambda _path: "session")
    monkeypatch.setattr(
        stage1_track_select,
        "export_choice",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("write failed")),
    )
    monkeypatch.setattr(
        "super_resolution.upscale_for_sam3", lambda image: image
    )

    try:
        stage1_track_select.export_tracks(
            Path("video.mp4"),
            [frame_path],
            {1: [candidate]},
            {(1, 0): stage1_track_select.pack_mask(mask)},
            1.0,
            "object",
            "sam3",
            "sam3.1",
        )
    except RuntimeError as exc:
        assert str(exc) == "write failed"
    else:
        raise AssertionError("export_tracks should propagate the write failure")

    assert json.loads((output_dir / "manifest.json").read_text()) == {"old": True}
    assert not list(output_dir.parent.glob("tracker_sam3.building-*"))


def test_tree_undo_snapshots_are_persistent_and_stack_in_order(tmp_path, monkeypatch):
    undo_dir = tmp_path / "undo"
    monkeypatch.setattr(viewer, "DEDUP_UNDO_DIR", undo_dir)
    monkeypatch.setattr(viewer, "DEDUP_UNDO_LIMIT", 30)
    first = {"version": 2, "nodes": [{"id": "root"}], "clusters": []}
    second = {
        "version": 2,
        "nodes": [{"id": "root"}, {"id": "cup"}],
        "clusters": [],
    }

    viewer._record_dedup_undo(first, "移动物体")
    viewer._record_dedup_undo(second, "修改节点名称：杯子")

    assert viewer._dedup_undo_info() == {
        "can_undo": True,
        "undo_action": "修改节点名称：杯子",
    }
    latest, restored, action, _overrides = viewer._load_latest_dedup_undo()
    assert restored == second
    assert action == "修改节点名称：杯子"
    latest.unlink()
    assert viewer._dedup_undo_info()["undo_action"] == "移动物体"


def test_mask_editor_saves_controlled_values_and_preserves_current_cluster(
    tmp_path, monkeypatch
):
    overrides_path = tmp_path / "overrides.json"
    undo_dir = tmp_path / "undo"
    layout = {
        "version": 2,
        "nodes": [{"id": "cups", "parent_id": None}],
        "clusters": [
            {"id": "red", "node_id": "cups", "member_ids": ["a"]},
            {"id": "blue", "node_id": "cups", "member_ids": ["b"]},
        ],
        "trash_instance_ids": [],
    }
    base = {
        "category": "cup", "size": "medium", "material": "ceramic",
        "shape": "container-like", "texture": "smooth",
    }
    saved = []

    def items():
        override = json.loads(overrides_path.read_text()) if overrides_path.exists() else {}
        color = override.get("a", {}).get("attributes", {}).get("color", "red")
        return {
            "a": _item("a", "cup") | {"attributes": base | {"color": color}},
            "b": _item("b", "cup") | {"attributes": base | {"color": "blue"}},
        }

    monkeypatch.setattr(viewer, "ATTRIBUTE_OVERRIDES", overrides_path)
    monkeypatch.setattr(viewer, "DEDUP_UNDO_DIR", undo_dir)
    monkeypatch.setattr(viewer, "_assert_no_model_job", lambda: None)
    monkeypatch.setattr(viewer, "_ensure_dedup_tree_layout", lambda: layout)
    monkeypatch.setattr(viewer, "load_dedup_tree_layout", lambda: layout)
    monkeypatch.setattr(viewer, "save_dedup_tree_layout", lambda value: saved.append(value))
    monkeypatch.setattr(viewer, "_dedup_tree_items", items)
    monkeypatch.setattr(viewer, "_dedup_tree_payload", lambda value: value)
    monkeypatch.setattr(viewer, "_schedule_library_sync", lambda value: 4)

    options = viewer._review_attribute_options()
    request = viewer.DedupTreeObjectUpdate(
        name="蓝色水杯",
        attributes={key: choices[1]["value"] for key, choices in options.items()},
    )
    request.attributes.update({
        "color": "blue", "size": "medium", "material": "ceramic",
        "shape": "container-like", "texture": "smooth",
    })
    result = viewer.update_dedup_tree_object("a", request)

    stored = json.loads(overrides_path.read_text())["a"]
    assert stored["display_name_zh"] == "蓝色水杯"
    assert stored["attributes"]["color"] == "blue"
    assert stored["attributes_zh"]["color"] == "蓝色"
    assert result["library_sync_revision"] == 4
    assert saved[-1]["clusters"] == layout["clusters"]
