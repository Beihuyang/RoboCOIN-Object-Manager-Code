import stage3_attribute as stage3
from manual_taxonomy import ManualTaxonomy, ROOT_ID


def test_attribute_input_requires_tracker_to_match_review_revision():
    assert stage3._review_tracking_is_current({
        "revision": 7, "tracked_revision": 7, "tracker_dirty": False,
    })
    assert not stage3._review_tracking_is_current({
        "revision": 7, "tracked_revision": 6, "tracker_dirty": False,
    })
    assert not stage3._review_tracking_is_current({
        "revision": 7, "tracked_revision": 7, "tracker_dirty": True,
    })
    assert not stage3._review_tracking_is_current({"revision": 7})


def test_object_prompt_leaves_vlm_identification_unconstrained():
    assert stage3._known_mask_label("object") == {}
    answer = {"object_name_hint": "cup", "attribute_ids": {"color": "color.red"}}
    assert stage3._apply_known_mask_label(answer, {}) == answer


def test_vlm_cache_fingerprint_changes_with_api_model(tmp_path, monkeypatch):
    ontology = tmp_path / "ontology.json"
    image = tmp_path / "best.jpg"
    ontology.write_text("{}")
    image.write_bytes(b"image")
    monkeypatch.setattr(stage3, "ONTOLOGY_PATH", ontology)
    instance = {"best_quality_path": str(image), "mask_prompt": "object"}

    first = stage3._fingerprint(instance, "api:https://example/v4:glm-a")
    second = stage3._fingerprint(instance, "api:https://example/v4:glm-b")

    assert first != second


def test_old_name_based_glm_annotation_is_not_reused():
    identity = "api:https://example/v4:glm-5.3-flash"
    paths = {
        "best_quality_path": "objects/a.jpg",
        "context_path": "objects/a_context.jpg",
        "context_mask_path": "objects/a_mask.png",
        "scene_frame_path": "objects/a_scene.jpg",
    }
    instance = {"instance_id": "cup_0", **paths}
    old = {
        **paths,
        "vlm_identity": identity,
        "object_name_hint": "cup",
        "attributes": {
            "category": "cup", "color": "red", "size": "small",
            "material": "ceramic", "shape": "round", "texture": "smooth",
        },
        "attribute_paths": {
            key: [{"id": f"{key}.value"}]
            for key in ("color", "size", "material", "shape", "texture")
        },
        "category_path": [
            {"id": "entity.n.01"},
            {"id": "physical_entity.n.01"},
            {"id": "object.n.01"},
            {"id": "cup.n.01"},
        ],
    }

    assert not stage3._legacy_annotation_is_reusable(old, instance, identity)
    current = {
        **old,
        "object_name_hint": "",
        "wordnet_selection_version": stage3.WORDNET_SELECTION_VERSION,
    }
    assert stage3._legacy_annotation_is_reusable(current, instance, identity)
    assert not stage3._legacy_annotation_is_reusable(
        {**current, "context_path": "objects/changed.jpg"}, instance, identity
    )
    assert not stage3._legacy_annotation_is_reusable(
        {**current, "vlm_identity": "api:other:model"}, instance, identity
    )


def test_named_prompt_supplies_identity_color_and_size():
    known = stage3._known_mask_label("small red cup")

    assert known == {
        "mask_prompt": "small red cup",
        "object_name": "cup",
        "attribute_ids": {
            "size": "size.small",
            "color": "color.red",
        },
    }
    merged = stage3._apply_known_mask_label({
        "object_name_hint": "mug",
        "attribute_ids": {
            "color": "color.blue",
            "material": "material.ceramic",
        },
    }, known)
    assert merged["object_name_hint"] == "cup"
    assert merged["attribute_ids"] == {
        "color": "color.red",
        "size": "size.small",
        "material": "material.ceramic",
    }


def test_size_taxonomy_is_available_to_attribute_annotation():
    ontology = stage3._load_ontology()
    size = ontology["attributes"]["size"]

    assert size["id"] == "size"
    assert {item["id"] for item in size["children"]} >= {
        "size.unknown", "size.small", "size.large"
    }


def test_wordnet_candidates_only_use_allowed_visible_physical_branches():
    wordnet = stage3._wordnet()
    allowed = {
        wordnet.synset(node_id)
        for node_id in stage3.WORDNET_ALLOWED_PHYSICAL_ROOTS
    }

    paths = stage3._wordnet_candidate_paths(wordnet, "cup")
    assert paths
    assert all(any(root in path for root in allowed) for path in paths)

    abstract_answer = {
        "object_name_hint": "attribute",
        "category_synset": "attribute.n.02",
    }
    assert stage3._validated_requested_wordnet_path(
        wordnet, abstract_answer
    ) is None
    fallback = stage3._resolve_single_pass_wordnet_path(wordnet, abstract_answer)
    assert fallback[-1] == wordnet.synset(stage3.WORDNET_CONCRETE_ROOT)


def test_matter_and_substance_are_allowed_but_other_physical_branches_are_not():
    wordnet = stage3._wordnet()

    for synset_id in ("matter.n.03", "substance.n.04"):
        assert stage3._is_physical_synset(wordnet, wordnet.synset(synset_id))
    assert stage3._is_physical_synset(wordnet, wordnet.synset("ice_cream.n.01"))
    for synset_id in ("process.n.06", "causal_agent.n.01", "thing.n.12"):
        assert not stage3._is_physical_synset(
            wordnet, wordnet.synset(synset_id)
        )
    assert stage3._is_physical_synset(wordnet, wordnet.synset("cup.n.01"))


def test_name_prompt_requests_only_plain_object_name():
    prompt = stage3._object_name_prompt(["object", "red cup", "bowl"])
    assert '"object_name": "<basic object noun>"' in prompt
    assert '"object_description": "<factual visual description>"' in prompt
    assert "首先生成中文基础物体名称" in prompt
    assert "No detector label" not in prompt
    assert "peer names" not in prompt
    assert "red cup" in prompt
    assert "bowl" in prompt
    assert 'candidate_index' in prompt
    assert "common singular English noun" in prompt
    assert "candidate_number" not in prompt
    assert "attribute_ids" not in prompt


def test_sam_prompt_candidates_use_only_scene_review_terms():
    assert stage3._sam_prompt_candidates({
        "mask_prompt": "object",
        "matched_prompts": [
            {"prompt": "animal toy"}, {"name": "toy model"}, "figurine",
        ],
        "review_source_prompts": ["toy", "animal", "object"],
    }) == [
        "toy", "animal"
    ]


def test_fingerprint_ignores_sam_candidate_names(tmp_path, monkeypatch):
    image = tmp_path / "best.png"
    image.write_bytes(b"pixels")
    base = {"best_quality_path": str(image), "mask_prompt": "object"}
    one = {**base, "matched_prompts": [{"prompt": "cup"}]}
    two = {**base, "matched_prompts": [{"prompt": "bowl"}]}
    monkeypatch.setattr(stage3, "PROMPT_VERSION", "test")

    assert stage3._fingerprint(one, "api:model") == stage3._fingerprint(
        two, "api:model"
    )


def test_identity_name_preserves_model_semantics_without_local_rewriting():
    assert stage3._identity_only_name("small red round ceramic cup") == "small red round ceramic cup"
    assert stage3._identity_only_name("Travel Mug") == "travel mug"
    assert stage3._identity_only_name("thermos") == "thermos"
    assert stage3._identity_only_name("calligraphy brush") == "calligraphy brush"
    assert stage3._identity_only_name("orange") == "orange"


def test_candidate_number_is_ignored_and_only_generated_name_is_used():
    selected, number = stage3._choose_object_name(
        {"candidate_number": 1, "object_name": "basket"},
        ["white storage box"],
    )
    assert (selected, number) == ("basket", 0)

    generated, number = stage3._choose_object_name(
        {"candidate_number": 0, "object_name": "small red ceramic cup"},
        ["bowl"],
    )
    assert (generated, number) == ("small red ceramic cup", 0)


def test_wordnet_lookup_prefers_full_phrase_and_keeps_ambiguous_senses():
    wordnet = stage3._wordnet()
    water_bottles, attempted = stage3._physical_name_synsets(
        wordnet, "water bottle"
    )
    assert attempted == ["water_bottle"]
    assert [node.name() for node in water_bottles] == ["water_bottle.n.01"]

    cups, attempted = stage3._physical_name_synsets(wordnet, "cup")
    assert attempted == ["cup"]
    assert len(cups) > 1
    assert {node.name() for node in cups} >= {"cup.n.01", "cup.n.05"}


def test_attribute_prompt_uses_local_chinese_labels_instead_of_model_translation():
    path = [{"id": "manual.cup", "label": "Cups", "definition": "drinking vessels"}]
    prompt = stage3._all_attributes_prompt(
        object_name="cup", object_description="a vessel used for drinking",
        category_path=path,
    )

    assert '"chinese_display"' not in prompt
    assert '"object_name"' not in prompt
    assert '"attribute_ids"' in prompt
    assert "prioritize category" in prompt
    assert '"category_nodes"' not in prompt
    assert '"attribute_values"' not in prompt


def test_attribute_prompt_uses_compact_flat_candidate_tables():
    prompt = stage3._all_attributes_prompt(
        object_name="cup", object_description="a drinking vessel", category_path=[]
    )

    assert '"material.metal"' in prompt
    assert '"color.red"' in prompt
    assert '"material.metal.steel"' not in prompt
    assert '"shape.elongated"' in prompt
    assert "mutually exclusive" in prompt
    assert len(prompt) < 9_000


def test_identity_description_is_not_derived_from_candidate_selection():
    description = stage3._identity_description({
        "object_description": (
            "a pencil-shaped butane torch used for pinpoint heating"
        )
    }, "pencil", 1)

    assert description == "a pencil-shaped butane torch used for pinpoint heating"


def test_production_flow_names_classifies_manual_tree_then_labels_attributes(monkeypatch):
    calls = []
    cup_path = [
        {"id": "manual.root", "label": "Tangible visible entities", "definition": "objects"},
        {"id": "manual.containers", "label": "Containers", "label_zh": "容器", "definition": "containers"},
        {"id": "manual.cup", "label": "cup", "label_zh": "杯子", "definition": "a vessel"},
    ]

    def generate(images, prompt, model, processor, device, max_new_tokens):
        calls.append(prompt)
        if "首先生成中文基础物体名称" in prompt:
            return {
                "object_name": "cup",
                "object_name_zh": "杯子",
                "object_description": "a vessel used for drinking",
                "object_description_zh": "一个杯子",
            }, '{"object_name":"red ceramic cup"}'
        return {
            "attribute_ids": {
                "color": "color.red",
                "size": "size.small",
                "material": "material.ceramic",
                "shape": "shape.compact",
                "texture": "texture.smooth",
            },
            "chinese_display": {
                "object_name": "杯子",
                "category_nodes": {},
                "attribute_values": {
                    "color": "红色", "size": "小型", "material": "陶瓷",
                    "shape": "圆形", "texture": "光滑",
                },
            },
        }, '{"attribute_ids":{}}'

    monkeypatch.setattr(stage3, "_generate_json", generate)
    monkeypatch.setattr(
        stage3,
        "_manual_taxonomy_choice",
        lambda *_args, **_kwargs: (cup_path, [{"method": "test"}], 1, None),
    )
    attributes, metadata = stage3.classify_all_attributes_single_pass(
        [], None, None, "api"
    )

    assert len(calls) == 2
    assert '"id": "manual.cup"' in calls[1]
    assert metadata["object_name_hint"] == "cup"
    assert metadata["object_description"] == "a vessel used for drinking"
    assert metadata["category_synset"] == "manual.cup"
    assert metadata["display_name_zh"] == "杯子"
    assert metadata["object_description_zh"] == "一个杯子"
    assert attributes["category"] == "cup"
    assert metadata["attributes_zh"] == {
        "color": "红色", "size": "小型", "material": "陶瓷",
        "shape": "紧凑块状", "texture": "平滑", "category": "杯子",
    }


def test_manual_choice_stops_at_existing_leaf_without_creating_nodes(tmp_path, monkeypatch):
    taxonomy = ManualTaxonomy(tmp_path / "dynamic.json")
    monkeypatch.setattr(stage3, "_MANUAL_TAXONOMY", taxonomy)
    broad_classes = taxonomy.children(ROOT_ID)
    implement_number = next(
        index for index, broad in enumerate(broad_classes, 1)
        if broad["label"] == "Tools"
    )
    answers = iter([
        ({"node_number": implement_number}, '{"node_number": 1}'),
        ({"choice": 1, "new_type": {
            "name_en": "brush", "name_zh": "刷子",
            "definition_en": "a bristled implement", "definition_zh": "带刷毛的物体",
        }}, '{"choice": 1}'),
    ])
    monkeypatch.setattr(
        stage3, "_generate_json",
        lambda *_args, **_kwargs: next(answers),
    )

    path, steps, calls, warning = stage3._manual_taxonomy_choice(
        [], "bristled implement", "a brush used for writing calligraphy",
        None, None, "api",
    )

    assert [node["label"] for node in path] == [
        "Tangible visible entities", "Tools",
    ]
    assert len(path) == 2
    assert calls == 1
    assert warning is None
    assert steps[-1]['method'] == 'fixed_tree_full_choice'
    assert taxonomy.children(path[-1]["id"]) == []


def test_manual_choice_prefers_exact_basic_name_over_functional_sibling(
    tmp_path, monkeypatch,
):
    taxonomy = ManualTaxonomy(tmp_path / "dynamic.json")
    monkeypatch.setattr(stage3, "_MANUAL_TAXONOMY", taxonomy)
    broad_classes = taxonomy.children(ROOT_ID)
    containers = next(
        broad for broad in broad_classes
        if broad["label"] == "Containers"
    )
    container_number = broad_classes.index(containers) + 1
    cup = taxonomy.add_dynamic(
        containers["id"], "cup", "a basic open vessel for holding liquid", "杯子", "容器"
    )
    taxonomy.add_dynamic(
        containers["id"], "glass", "a drinking vessel used to hold beverages", '玻璃杯', '容器'
    )
    prompts = []

    def generate(_images, prompt, *_args, **_kwargs):
        prompts.append(prompt)
        return {"node_number": next(i for i,n in enumerate(taxonomy.all_nodes()) if n['id']==cup['id'])}, '{}'

    monkeypatch.setattr(stage3, "_generate_json", generate)
    path, steps, calls, warning = stage3._manual_taxonomy_choice(
        [], "cup", "a vessel used for drinking", None, None, "api", "杯子", "一个杯子",
    )

    assert path[-1]["id"] == cup["id"]
    assert path[-1]["label"] == "cup"
    assert calls == 1
    assert warning is None
    assert len(prompts) == 1
    assert steps[-1]["method"] == "fixed_tree_full_choice"
