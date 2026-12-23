import json

import pytest

import postprocess_identity_taxonomy as canonicalizer
from manual_taxonomy import ManualTaxonomy, ROOT_ID
import viewer


def test_glm_decides_family_merges_and_keeps_all_instances_and_attributes(tmp_path):
    taxonomy = ManualTaxonomy(tmp_path / 'dynamic.json')
    parent = next(n for n in taxonomy.children(ROOT_ID) if n['label'] == 'Apparel')
    leaves = [taxonomy.add_dynamic(parent['id'], name, 'a visible target')
              for name in ('novel footwear subtype', 'another footwear subtype')]
    attributes = tmp_path / 'attributes.jsonl'
    original = [{
        'instance_id': str(i), 'annotation_complete': True,
        'object_description': 'only the lower part is visible',
        'attributes': {'category': n['label'], 'color': color},
        'attribute_paths': {'color': [{'id': color}]},
        'category_path': taxonomy.path_to(n['id']),
    } for i, (n, color) in enumerate(zip(leaves, ('red', 'blue')))]
    attributes.write_text('\n'.join(json.dumps(r) for r in original))

    class Backend:
        def generate_json(self, images, prompt, max_new_tokens):
            assert images is None
            return {'nodes': {n['id']: {
                'name': 'shoe', 'definition': 'an article enclosing a foot',
                'broad_id': parent['id'],
            } for n in leaves}}, '{}'

    report = canonicalizer.migrate(
        attributes, Backend(), taxonomy.dynamic_path, tmp_path / 'report.json'
    )
    result = [json.loads(line) for line in attributes.read_text().splitlines()]
    assert report['canonical_nodes'] == 1
    assert len(result) == 2
    assert {r['object_name_hint'] for r in result} == {'shoe'}
    assert len({r['category_node_id'] for r in result}) == 1
    assert [r['attributes']['color'] for r in result] == ['red', 'blue']
    assert [r['attribute_paths'] for r in result] == [r['attribute_paths'] for r in original]
    assert all(r['object_description'] == 'only the lower part is visible' for r in result)
    assert all(len(r['category_path']) == 3 for r in result)


def test_incomplete_glm_mapping_never_rewrites_source(tmp_path):
    taxonomy = ManualTaxonomy(tmp_path / 'dynamic.json')
    parent = taxonomy.children(ROOT_ID)[0]
    leaf = taxonomy.add_dynamic(parent['id'], 'target', 'visible target')
    attributes = tmp_path / 'attributes.jsonl'
    source = json.dumps({'instance_id': 'a', 'annotation_complete': True,
                         'category_path': taxonomy.path_to(leaf['id'])})
    attributes.write_text(source)
    dynamic_before = taxonomy.dynamic_path.read_text()

    class Backend:
        def generate_json(self, *args, **kwargs):
            return {'nodes': {}}, '{}'

    with pytest.raises(RuntimeError):
        canonicalizer.migrate(attributes, Backend(), taxonomy.dynamic_path,
                              tmp_path / 'report.json')
    assert attributes.read_text() == source
    assert taxonomy.dynamic_path.read_text() == dynamic_before


def test_ui_never_adds_dictionary_sense_numbers_to_duplicate_labels():
    nodes = [{'id': 'manual.dynamic.a', 'label_zh': '笔', 'definition_zh': '一种笔'},
             {'id': 'manual.dynamic.b', 'label_zh': '笔', 'definition_zh': '另一种笔'}]
    result = viewer._localized_category_nodes(nodes, {})
    assert [n['display_label_zh'] for n in result] == ['笔', '笔']
