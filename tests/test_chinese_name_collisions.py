import json

import pytest
from PIL import Image

import dedup_tree
from manual_taxonomy import ManualTaxonomy, ROOT_ID
from resolve_chinese_name_collisions import resolve_collisions


def dataset(tmp_path):
    taxonomy = ManualTaxonomy(tmp_path / 'dynamic.json')
    parent = taxonomy.children(ROOT_ID)[0]
    leaves = [taxonomy.add_dynamic(parent['id'], name, 'a target', '同名', '目标定义')
              for name in ('alpha', 'beta')]
    rows = []
    for i, node in enumerate(leaves):
        image = tmp_path / f'{i}.png'
        Image.new('RGB', (10, 10), 'white').save(image)
        rows.append({
            'instance_id': str(i), 'annotation_complete': True,
            'best_quality_path': str(image), 'category_path': taxonomy.path_to(node['id']),
            'object_name_hint': node['label'], 'display_name_zh': '同名',
            'object_description': 'only part is visible', 'object_description_zh': '只看见局部',
            'attributes': {'category': node['label'], 'color': 'white', 'size': 'small',
                           'material': 'metal', 'shape': 'compact', 'texture': 'smooth'},
            'attributes_zh': {'category': '同名', 'color': '白色'},
            'attribute_paths': {},
        })
    path = tmp_path / 'attributes.jsonl'
    path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows))
    return taxonomy, leaves, parent, path


@pytest.mark.parametrize('merge', [True, False])
def test_model_decides_merge_or_distinct_names_and_cluster_identity(tmp_path, merge):
    taxonomy, nodes, parent, path = dataset(tmp_path)

    class Backend:
        def generate_json(self, images, prompt, max_new_tokens):
            assert len(images) == 2
            assert '只看见局部' in prompt
            sets = [[n['id'] for n in nodes]] if merge else [[n['id']] for n in nodes]
            return {'groups': [{
                'source_ids': ids, 'name_en': f'type {i}', 'name_zh': f'类型{i}',
                'definition_en': 'a distinct type', 'definition_zh': '独立类型',
                'parent_id': parent['id'],
            } for i, ids in enumerate(sets)]}, '{}'

    result = resolve_collisions(path, Backend(), taxonomy.dynamic_path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert result['requests'] == 1
    assert result['merged_nodes'] == (1 if merge else 0)
    assert len(rows) == 2
    assert {r['instance_id'] for r in rows} == {'0', '1'}
    assert all(r['object_description_zh'] == '只看见局部' for r in rows)
    assert all(r['attributes']['color'] == 'white' for r in rows)
    assert len({r['category_node_id'] for r in rows}) == (1 if merge else 2)
    assert len(dedup_tree.generate_layout(rows)['clusters']) == (1 if merge else 2)
    assert (path.parent / 'chinese_name_collision_report.json').is_file()
    assert (type(path)(result['backup']) / path.name).is_file()
    if merge:
        rows[1]['attributes']['color'] = 'black'
        assert len(dedup_tree.generate_layout(rows)['clusters']) == 2


def test_invalid_partition_preserves_original_data_and_taxonomy(tmp_path):
    taxonomy, nodes, parent, path = dataset(tmp_path)
    original, original_taxonomy = path.read_bytes(), taxonomy.dynamic_path.read_bytes()

    class Backend:
        def generate_json(self, *args, **kwargs):
            return {'groups': []}, '{}'

    with pytest.raises(ValueError):
        resolve_collisions(path, Backend(), taxonomy.dynamic_path)
    assert path.read_bytes() == original
    assert taxonomy.dynamic_path.read_bytes() == original_taxonomy


def test_no_collision_makes_no_api_request_or_file_write(tmp_path):
    taxonomy, nodes, parent, path = dataset(tmp_path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]['category_path'][-1]['label_zh'] = '另一个名称'
    path.write_text('\n'.join(json.dumps(r) for r in rows))
    original = path.read_bytes()

    class Backend:
        def generate_json(self, *args, **kwargs):
            raise AssertionError('No collision should need an API call')

    assert resolve_collisions(path, Backend(), taxonomy.dynamic_path)['requests'] == 0
    assert path.read_bytes() == original


def test_current_bilingual_names_override_stale_translation_cache(monkeypatch):
    monkeypatch.setattr(dedup_tree, '_wordnet_translations', lambda: {
        'manual.node': {'label_zh': '旧名称', 'definition_zh': '旧定义'}
    })
    node = dedup_tree._node_summary({'id': 'manual.node', 'label_zh': '新名称',
                                    'definition_zh': '新定义'})
    assert node['label_zh'] == '新名称'
    assert node['definition_zh'] == '新定义'
