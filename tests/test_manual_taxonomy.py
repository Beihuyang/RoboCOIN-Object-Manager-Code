import json

from manual_taxonomy import ManualTaxonomy, ROOT_ID


def test_manual_taxonomy_has_fixed_intrinsic_classes(tmp_path):
    taxonomy = ManualTaxonomy(tmp_path / "dynamic.json")
    labels = {node["label"] for node in taxonomy.children(ROOT_ID)}
    assert len(labels) == 31
    assert {"People", "Body parts", "Animals", "Plants", "Fungi"} <= labels
    assert 'Unresolved' not in labels
    ordered = taxonomy.children(ROOT_ID)
    assert [node["priority"] for node in ordered] == list(range(1, 32))
    assert all(node.get("label_zh") and node.get("definition_zh") for node in ordered)
    assert all(not taxonomy.children(node['id']) for node in taxonomy.children(ROOT_ID))



def test_dynamic_node_is_stable_reused_and_persisted(tmp_path):
    path = tmp_path / "dynamic.json"
    taxonomy = ManualTaxonomy(path)
    parent = next(
        node["id"] for node in taxonomy.children(ROOT_ID)
        if node["label"] == "Devices"
    )
    first = taxonomy.add_dynamic(parent, "Network devices", "devices connecting networks")
    second = taxonomy.add_dynamic(parent, "network devices", "a different wording")
    reloaded = ManualTaxonomy(path)

    assert first["id"] == second["id"]
    assert reloaded.node(first["id"])["label"] == "Network devices"
    assert len([n for n in json.loads(path.read_text())["nodes"] if not n.get("is_fallback")]) == 1
    assert len(reloaded.path_to(first["id"])) == 3


def test_only_exact_glm_names_are_reused_without_semantic_rules(tmp_path):
    taxonomy = ManualTaxonomy(tmp_path / "dynamic.json")
    groups = taxonomy.children(ROOT_ID)
    first = taxonomy.add_dynamic(
        groups[0]["id"], "Animal model toys", "toy animal models"
    )
    second = taxonomy.add_dynamic(
        groups[0]["id"], "model animal toy", "models representing animals"
    )
    other_scene = taxonomy.add_dynamic(
        groups[1]["id"], "model animal toy", "models representing animals"
    )

    assert first["id"] != second["id"]
    assert other_scene["id"] != second["id"]


def test_dynamic_node_preserves_glm_output_without_deleting_words(tmp_path):
    taxonomy = ManualTaxonomy(tmp_path / "dynamic.json")
    scene = taxonomy.children(ROOT_ID)[0]
    blue = taxonomy.add_dynamic(scene["id"], "small blue plastic cup", "a vessel")
    plain = taxonomy.add_dynamic(scene["id"], "cup", "another vessel")

    assert blue["label"] == "small blue plastic cup"
    assert blue["id"] != plain["id"]


def test_dynamic_nodes_cannot_become_parents(tmp_path):
    taxonomy = ManualTaxonomy(tmp_path / "dynamic.json")
    scene = taxonomy.children(ROOT_ID)[0]
    leaf = taxonomy.add_dynamic(scene["id"], "Cup", "a drinking vessel")

    try:
        taxonomy.add_dynamic(leaf["id"], "Nested cup", "an invalid fourth level")
    except ValueError as exc:
        assert "directly under a fixed intrinsic class" in str(exc)
    else:
        raise AssertionError("a fourth taxonomy level was accepted")


def test_legacy_deep_dynamic_nodes_are_not_loaded(tmp_path):
    path = tmp_path / "dynamic.json"
    path.write_text(json.dumps({"version": 1, "nodes": [{
        "id": "manual.dynamic.old",
        "label": "Heating tools",
        "definition": "old intermediate category",
        "parent_id": "manual.subgroup.tools.and.equipment.hand.tools",
        "origin": "glm_created",
    }]}))

    taxonomy = ManualTaxonomy(path)
    assert all(node["id"] != "manual.dynamic.old" for node in taxonomy.all_nodes())


def test_parent_assignment_preserves_model_choice_without_owner_table(tmp_path):
    taxonomy = ManualTaxonomy(tmp_path / "dynamic.json")
    broad = {node["label"]: node for node in taxonomy.children(ROOT_ID)}
    cases = [
        ("stone", "Substances"), ("cup", "Containers"),
        ("electric drill", "Tools"), ("circuit board", "Devices"),
        ("lid", "Hardware"), ("cabinet", "Furniture"),
    ]
    for name, expected in cases:
        node = taxonomy.add_dynamic(broad[expected]["id"], name, "a target")
        assert node["parent_id"] == broad[expected]["id"]
        reused = taxonomy.add_dynamic(broad["Toys"]["id"], name, "a target")
        assert reused["id"] != node["id"]
        assert len(taxonomy.path_to(node["id"])) == 3
    reloaded = ManualTaxonomy(taxonomy.dynamic_path)
    assert len(reloaded.all_nodes()) == len(taxonomy.all_nodes())


def test_explicit_ids_survive_unresolved_homonyms_when_loading(tmp_path):
    path = tmp_path / 'dynamic.json'
    taxonomy = ManualTaxonomy(path)
    parent = taxonomy.children(ROOT_ID)[0]
    taxonomy.add_dynamic(parent['id'], 'first type', 'definition')
    taxonomy.add_dynamic(parent['id'], 'second type', 'definition')
    stored = json.loads(path.read_text())
    stored['nodes'][1]['label'] = stored['nodes'][0]['label']
    path.write_text(json.dumps(stored))
    loaded = ManualTaxonomy(path)
    assert len(loaded.all_nodes()) == len(taxonomy.all_nodes())
    assert loaded.find_equivalent(stored['nodes'][0]['label']) is None
