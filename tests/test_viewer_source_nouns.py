from pathlib import Path

import viewer


def test_dedup_object_includes_all_review_prompt_sources(monkeypatch, tmp_path):
    image = tmp_path / "best.jpg"
    image.write_bytes(b"image")
    monkeypatch.setattr(viewer, "resolve_project_path", lambda value: Path(value))
    monkeypatch.setattr(viewer, "portable_path", str)
    monkeypatch.setattr(viewer, "_track_image_url", lambda value: f"/tracks/{Path(value).name}")
    monkeypatch.setattr(viewer, "prompt_zh", lambda value: f"中译:{value}")

    result = viewer._dedup_tree_object({
        "instance_id": "instance-1",
        "object_id": 1,
        "session_key": "session",
        "best_quality_path": str(image),
        "attributes": {},
        "mask_prompt": "object",
        "matched_prompts": [{"prompt": "cup"}],
        "sam_name_candidates": ["cup", "mug"],
        "selected_sam_candidate_number": 2,
        "display_name_zh": "马克杯",
        "review_source_prompts": ["object", "mug", "water bottle"],
    })

    assert result["source_nouns"] == [
        {
            "text": "mug", "text_zh": "马克杯", "selected": True,
            "source_type": "scene_candidate",
        },
        {
            "text": "water bottle",
            "text_zh": "中译:water bottle",
            "selected": False,
            "source_type": "scene_candidate",
        },
    ]
    assert result["best_url"]=="/api/dedup-tree/preview/instance-1?style=context40-pad10"


def test_versioned_track_image_url_changes_when_preview_is_replaced(
    monkeypatch, tmp_path,
):
    image = tmp_path / "preview.png"
    image.write_bytes(b"old")
    monkeypatch.setattr(viewer, "portable_path", str)
    monkeypatch.setattr(
        viewer, "_track_image_url", lambda value: f"/tracks/{Path(value).name}"
    )

    old_url = viewer._versioned_track_image_url(image)
    image.write_bytes(b"replacement-image")
    new_url = viewer._versioned_track_image_url(image)

    assert old_url != new_url
    assert old_url.startswith("/tracks/preview.png?v=")
    assert new_url.startswith("/tracks/preview.png?v=")
