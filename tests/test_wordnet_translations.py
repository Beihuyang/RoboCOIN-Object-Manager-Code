import json

import wordnet_translations as translations


def test_collect_nodes_deduplicates_category_paths(tmp_path):
    path = tmp_path / "attributes.jsonl"
    node = {"id": "cup.n.01", "label": "cup", "definition": "a drinking vessel"}
    path.write_text("\n".join([
        json.dumps({"category_path": [node]}),
        json.dumps({"category_path": [node]}),
    ]))

    assert translations.collect_nodes(path) == {"cup.n.01": node}


def test_collect_nodes_includes_object_identity(tmp_path):
    path = tmp_path / "attributes.jsonl"
    path.write_text(json.dumps({
        "instance_id": "cup_0",
        "object_name_hint": "cup",
        "object_description": "a vessel used for drinking",
        "category_path": [],
    }) + "\n")

    assert translations.collect_nodes(path)["identity.cup_0"] == {
        "id": "identity.cup_0",
        "label": "cup",
        "definition": "a vessel used for drinking",
    }


def test_apply_translations_updates_identity_and_leaf_category(tmp_path):
    path = tmp_path / "attributes.jsonl"
    path.write_text(json.dumps({
        "instance_id": "cup_0",
        "attributes_zh": {"color": "红色"},
        "category_path": [{
            "id": "manual.cups", "label": "Cups", "definition": "vessels"
        }],
    }) + "\n")
    translations.apply_translations_to_attributes(path, {
        "identity.cup_0": {"label_zh": "杯子", "definition_zh": "饮用容器"},
        "manual.cups": {"label_zh": "杯具", "definition_zh": "饮用器皿"},
    })
    item = json.loads(path.read_text())
    assert item["display_name_zh"] == "杯子"
    assert item["object_description_zh"] == "饮用容器"
    assert item["attributes_zh"]["category"] == "杯具"
    assert item["category_path"][0]["label_zh"] == "杯具"


def test_translation_removes_candidate_and_selection_metadata(tmp_path):
    path = tmp_path / "attributes.jsonl"
    path.write_text(json.dumps({
        "instance_id": "holder_0",
        "object_name_hint": "holder",
        "object_description": "a container used to hold pens on a desk",
        "sam_name_candidates": ["pencil", "holder"],
        "review_source_prompts": ["object", "pencil", "holder"],
        "selected_sam_candidate_number": 2,
        "category_path": [],
    }) + "\n")

    translations.apply_translations_to_attributes(path, {
        "identity.holder_0": {
            "label_zh": "笔筒",
            "definition_zh": "放在桌上用于插放笔的容器",
        },
    })

    item = json.loads(path.read_text())
    assert item["object_name_hint"] == "holder"
    assert "selected_sam_candidate_number" not in item
    assert "sam_name_candidates" not in item
    assert item["display_name_zh"] == "笔筒"
    assert item["object_description_zh"] == "放在桌上用于插放笔的容器"


def test_parse_translations_accepts_only_complete_offered_ids():
    offered = {
        "cup.n.01": {"id": "cup.n.01", "label": "cup", "definition": "vessel"},
        "plate.n.04": {"id": "plate.n.04", "label": "plate", "definition": "dish"},
    }
    answer = {"translations": {
        "cup.n.01": {"label_zh": "杯子", "definition_zh": "饮水容器"},
        "plate.n.04": {"label_zh": "盘子", "definition_zh": ""},
        "invented.n.01": {"label_zh": "虚构", "definition_zh": "不应接受"},
    }}

    assert translations.parse_translations(answer, offered) == {
        "cup.n.01": {"label_zh": "杯子", "definition_zh": "饮水容器"}
    }


def test_translate_missing_batches_and_persists_all_nodes(tmp_path):
    output = tmp_path / "translations.json"

    class Backend:
        def __init__(self):
            self.calls = []

        def generate_json(self, images, prompt, max_new_tokens):
            self.calls.append(prompt)
            requested = []
            for node_id in ("cup.n.01", "plate.n.04"):
                if node_id in prompt:
                    requested.append(node_id)
            return {"translations": {
                node_id: {
                    "label_zh": "杯子" if node_id.startswith("cup") else "盘子",
                    "definition_zh": "清晰中文定义",
                }
                for node_id in requested
            }}, "raw"

    nodes = {
        "cup.n.01": {"id": "cup.n.01", "label": "cup", "definition": "vessel"},
        "plate.n.04": {"id": "plate.n.04", "label": "plate", "definition": "dish"},
    }
    backend = Backend()
    result = translations.translate_missing(
        nodes, {}, backend, batch_size=100, output_path=output
    )

    assert len(backend.calls) == 1
    assert set(result) == set(nodes)
    assert json.loads(output.read_text())["cup.n.01"]["label_zh"] == "杯子"


def test_translate_missing_invalidates_identity_when_english_changes(tmp_path):
    output = tmp_path / "translations.json"
    nodes = {
        "identity.mask_0": {
            "id": "identity.mask_0",
            "label": "calligraphy brush",
            "definition": "a brush used for writing calligraphy",
        }
    }
    cached = {
        "identity.mask_0": {
            "label_zh": "笔筒",
            "definition_zh": "用于收纳笔的容器",
            "source_fingerprint": "old-english-content",
        }
    }

    class Backend:
        def generate_json(self, images, prompt, max_new_tokens):
            assert "calligraphy brush" in prompt
            return {"translations": {
                "identity.mask_0": {
                    "label_zh": "毛笔",
                    "definition_zh": "用于书写书法的毛刷笔",
                }
            }}, "raw"

    result = translations.translate_missing(
        nodes, cached, Backend(), batch_size=100, output_path=output
    )

    assert result["identity.mask_0"]["label_zh"] == "毛笔"
    assert result["identity.mask_0"]["source_fingerprint"] != "old-english-content"


def test_translate_missing_bisects_truncated_large_response(tmp_path):
    class Backend:
        def __init__(self):
            self.sizes = []

        def generate_json(self, images, prompt, max_new_tokens):
            requested = [node_id for node_id in nodes if node_id in prompt]
            self.sizes.append(len(requested))
            if len(requested) > 2:
                raise json.JSONDecodeError("truncated", "{", 1)
            return {"translations": {
                node_id: {"label_zh": node_id, "definition_zh": "中文定义"}
                for node_id in requested
            }}, "raw"

    nodes = {
        f"node{i}.n.01": {
            "id": f"node{i}.n.01", "label": f"node{i}", "definition": "item"
        }
        for i in range(8)
    }
    backend = Backend()
    result = translations.translate_missing(
        nodes, {}, backend, batch_size=8, output_path=tmp_path / "out.json"
    )

    assert set(result) == set(nodes)
    assert backend.sizes[0] == 8
    assert max(backend.sizes[1:]) == 4
    assert backend.sizes.count(2) == 4


def test_translate_missing_runs_independent_packages_in_parallel(tmp_path):
    import threading
    import time

    nodes = {
        f"node{i}": {
            "id": f"node{i}", "label": f"item{i}", "definition": "item"
        }
        for i in range(4)
    }

    class Backend:
        def __init__(self):
            self.lock = threading.Lock()
            self.active = 0
            self.max_active = 0

        def generate_json(self, images, prompt, max_new_tokens):
            requested = [node_id for node_id in nodes if node_id in prompt]
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            try:
                time.sleep(0.03)
                return {"translations": {
                    node_id: {
                        "label_zh": node_id,
                        "definition_zh": "中文定义",
                    }
                    for node_id in requested
                }}, "raw"
            finally:
                with self.lock:
                    self.active -= 1

    backend = Backend()
    result = translations.translate_missing(
        nodes, {}, backend, batch_size=1,
        output_path=tmp_path / "parallel.json", concurrency=2,
    )

    assert set(result) == set(nodes)
    assert backend.max_active == 2
