import dedup_tree
import stage3_attribute as stage3


class FakeSynset:
    def __init__(self, name, children=()):
        self._name = name
        self._children = list(children)

    def name(self):
        return self._name

    def lemmas(self):
        label = self._name.split(".", 1)[0]
        return [type("Lemma", (), {"name": lambda self: label})()]

    def definition(self):
        return f"definition of {self._name}"

    def hyponyms(self):
        return list(self._children)


def test_dag_navigation_does_not_need_an_object_name(monkeypatch):
    leaf = FakeSynset("cup.n.01")
    object_root = FakeSynset("object.n.01", [leaf])
    matter = FakeSynset("matter.n.03")
    substance = FakeSynset("substance.n.04")
    physical = FakeSynset("physical_entity.n.01")
    entity = FakeSynset("entity.n.01")
    nodes = {node.name(): node for node in (
        entity, physical, object_root, matter, substance, leaf
    )}
    fake_wordnet = type("WordNet", (), {"synset": lambda self, name: nodes[name]})()
    answers = iter([({"choice": 1}, "object"), ({"choice": 1}, "cup")])
    prompts = []

    def generate(_images, prompt, *_args, **_kwargs):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr(stage3, "_wordnet", lambda: fake_wordnet)
    monkeypatch.setattr(stage3, "_is_physical_synset", lambda _wn, _node: True)
    monkeypatch.setattr(stage3, "_generate_json", generate)

    path, steps, calls, warning = stage3._dag_wordnet_choice(
        [object()], None, None, "api"
    )

    assert [node.name() for node in path] == [
        "entity.n.01", "physical_entity.n.01", "object.n.01", "cup.n.01"
    ]
    assert calls == 2
    assert warning is None
    assert all(step["method"] == "filtered_wordnet_dag_direct_child" for step in steps)
    assert all("object_name" not in prompt for prompt in prompts)


def test_wordtree_prefers_path_reusing_existing_nodes(monkeypatch):
    def node(node_id):
        return {"id": node_id, "label": node_id, "definition": node_id}

    root, shared, alternate = node("entity.n.01"), node("shared.n.01"), node("alt.n.01")
    first, second = node("first.n.01"), node("second.n.01")
    paths = {
        "first.n.01": [[root, shared, first]],
        "second.n.01": [
            [root, alternate, second],
            [root, shared, second],
        ],
    }
    monkeypatch.setattr(
        dedup_tree, "_wordnet_paths_for_leaf", lambda leaf_id: paths[leaf_id]
    )
    items = [
        {"instance_id": "a", "category_path": [root, first], "attributes": {}},
        {"instance_id": "b", "category_path": [root, second], "attributes": {}},
    ]

    selected = dedup_tree.wordtree_paths(items)

    assert [item["id"] for item in selected["second.n.01"]] == [
        "entity.n.01", "shared.n.01", "second.n.01"
    ]
