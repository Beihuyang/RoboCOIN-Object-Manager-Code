import json
from copy import deepcopy

import rerun_identity_only as identity
import stage3_attribute as stage


def row():
    return {'instance_id':'kept','annotation_complete':True,'review_source_prompts':['object','cup','Paper Board'],
            'object_name_hint':'old','display_name_zh':'旧名','object_description':'old description',
            'object_description_zh':'旧描述','attributes':{'category':'old category','color':'red'},
            'category_path':[{'id':'manual.root'}],'fingerprint':'unchanged-image-generation'}


class Backend:
    concurrency=2
    def generate_json(self,images,prompt,**kwargs):
        assert 'Paper Board' in prompt
        return {'candidate_index':2,'object_name':'invented','object_name_zh':'纸板',
                'object_description':'a board','object_description_zh':'一块纸板'}, '{}'


def test_names_only_write_does_not_change_tree_attributes_or_library(tmp_path,monkeypatch):
    monkeypatch.setattr(stage,'_judgment_images',lambda r:[])
    monkeypatch.setattr(stage,'_manual_taxonomy_choice',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('must not classify')))
    work=tmp_path/'work';work.mkdir()
    original=row()
    (work/'attributes.jsonl').write_text(json.dumps(original)+'\n')
    (work/'dedup_tree_layout.json').write_text('tree bytes unchanged')
    (work/'attribute_overrides.json').write_text(json.dumps({'kept':{'display_name_zh':'人工旧名','attributes':{'color':'blue'}}}))
    library=tmp_path/'new_library';library.mkdir();(library/'sentinel').write_bytes(b'library unchanged')
    registry=tmp_path/'object_id_registry.json';registry.write_bytes(b'IDs unchanged')
    result=identity.run(work,Backend())
    after=json.loads((work/'attributes.jsonl').read_text())
    assert after['object_name_hint']=='Paper Board'
    assert {k:v for k,v in after.items() if k not in identity.IDENTITY_FIELDS} == {k:v for k,v in original.items() if k not in identity.IDENTITY_FIELDS}
    assert (work/'dedup_tree_layout.json').read_text()=='tree bytes unchanged'
    assert (library/'sentinel').read_bytes()==b'library unchanged'
    assert registry.read_bytes()==b'IDs unchanged'
    overrides=json.loads((work/'attribute_overrides.json').read_text())
    assert overrides['kept']=={'display_name_zh':'纸板','attributes':{'color':'blue'}}
    assert result['updated']==1 and not result['failures']


def test_failed_identity_retains_existing_data(tmp_path,monkeypatch):
    monkeypatch.setattr(stage,'_judgment_images',lambda r:[])
    class Invalid:
        def generate_json(self,*a,**kw):return {'candidate_index':999}, '{}'
    original=row();p=tmp_path/'attributes.jsonl';p.write_text(json.dumps(original)+'\n')
    result=identity.run(tmp_path,Invalid())
    assert result['updated']==0 and 'kept' in result['failures']
    assert json.loads(p.read_text())==original
