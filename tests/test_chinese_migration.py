from copy import deepcopy
import reclassify_chinese as migration
import stage3_attribute as stage
from manual_taxonomy import ManualTaxonomy, ROOT_ID


def test_migration_reuses_chinese_and_preserves_five_attributes(tmp_path, monkeypatch):
    taxonomy = ManualTaxonomy(tmp_path / 'dynamic.json')
    broad = next(n for n in taxonomy.children(ROOT_ID) if n['label_zh'] == '容器')
    leaf = taxonomy.add_dynamic(broad['id'], 'cup', 'vessel', '杯子', '容器')
    monkeypatch.setattr(stage, '_judgment_images', lambda r: [])
    monkeypatch.setattr(stage, '_manual_taxonomy_choice', lambda *a, **kw: (taxonomy.path_to(leaf['id']), [], 1, None))
    row = {'instance_id': 'kept', 'display_name_zh': '杯子', 'object_description_zh': '一个杯子',
           'attributes': {'category': 'old', 'color': 'red', 'material': 'plastic', 'shape': 'compact', 'size': 'small', 'texture': 'smooth'}}
    before = deepcopy(row)
    out = migration.migrate_row(row, None)
    assert row == before
    assert out['instance_id'] == row['instance_id']
    assert all(out['attributes'][k] == v for k, v in row['attributes'].items() if k != 'category')
    assert out['attributes_zh']['category'] == '杯子'


def test_chinese_choice_never_sends_english_identity(tmp_path, monkeypatch):
    taxonomy = ManualTaxonomy(tmp_path / 'dynamic.json')
    monkeypatch.setattr(stage, '_MANUAL_TAXONOMY', taxonomy)
    broads = taxonomy.children(ROOT_ID)
    broad = next(n for n in broads if n['label_zh'] == '容器')
    taxonomy.add_dynamic(broad['id'], 'cup', 'english definition', '杯子', '容器')
    prompts = []
    def generate(images, prompt, *a, **kw):
        prompts.append(prompt)
        return {'node_number': next(i for i,n in enumerate(taxonomy.all_nodes()) if n.get('label_zh')=='杯子')}, '{}'
    monkeypatch.setattr(stage, '_generate_json', generate)
    path, *_ = stage._manual_taxonomy_choice([], 'DO_NOT_SEND_ENGLISH', 'SECRET_DESCRIPTION', None, None, 'api', '杯子', '一个杯子')
    assert path[-1]['label_zh'] == '杯子'
    assert len(prompts) == 1
    assert 'DO_NOT_SEND_ENGLISH' not in prompts[0]
    assert 'SECRET_DESCRIPTION' not in prompts[0]
    assert '收：' in prompts[0] and '不收：' in prompts[0]
