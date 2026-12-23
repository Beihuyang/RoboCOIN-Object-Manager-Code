import json
from pathlib import Path
from copy import deepcopy

from attribute_values import resolve_attribute
from recover_saved_attributes import run,migrate_texture_row
import whole_tree_category_dedup as storage
import dedup_tree
from fixed_taxonomy import FixedTaxonomy,CLASSIFICATION_VERSION


ROOTS=json.loads((Path(__file__).resolve().parents[1]/'ontology/attribute_taxonomies.json').read_text())['attributes']
OLD=[
    ('smooth','smooth','平滑','texture.smooth'),
    ('rough','rough granular','粗糙颗粒','texture.granular'),
    ('bumpy','raised bumps','颗粒凸起','texture.granular'),
    ('ridged','ridged or grooved','沟槽或凸棱','texture.undulating'),
    ('wrinkled','wrinkled','褶皱','texture.undulating'),
    ('fibrous','fibrous or fabric-like','纤维或布面','texture.fibrous'),
    ('perforated','mesh or perforated','网格或孔洞','texture.perforated'),
    ('porous','porous or spongy','海绵多孔','texture.perforated'),
    ('unknown','unknown','无法判断','texture.unknown'),
]


def test_texture_options_are_flat_six_and_legacy_values_are_unambiguous():
    options=ROOTS['texture']['children']
    assert len(options)==6 and all(not n.get('children') for n in options)
    assert {n['label_zh'] for n in options}=={'平滑','颗粒纹','起伏纹','纤维纹','孔洞纹','无法判断'}
    for short,en,zh,target in OLD:
        for value in ('texture.'+short,short,en,zh):
            result=resolve_attribute(ROOTS['texture'],value)
            assert result['accepted_id']==target


def fixture(tmp_path):
    w=tmp_path/'work';w.mkdir();tree=FixedTaxonomy()
    leaf=next(n for n in tree.all_nodes() if n['label_zh']=='杯子')
    rows=[]
    for i,(short,en,zh,target) in enumerate(OLD):
        rows.append({'instance_id':str(i),'annotation_complete':True,'wordnet_selection_version':CLASSIFICATION_VERSION,
                     'category_path':tree.path_to(leaf['id']),'category_node_id':leaf['id'],
                     'display_name_zh':'杯子','object_name_hint':'cup','object_description':'kept','object_description_zh':'原描述',
                     'attributes':{'category':leaf['label'],'color':'red','size':'small','material':'ceramic','shape':'container-like','texture':en},
                     'attributes_zh':{'texture':zh},'attribute_paths':{'texture':[{'id':'texture'},{'id':'texture.'+short}]},
                     'raw_output':'unchanged raw response'})
    (w/'attributes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    layout=dedup_tree.generate_layout(rows);(w/'dedup_tree_layout.json').write_text(json.dumps(layout))
    return w,rows,layout


def test_texture_migration_merges_only_the_three_specified_pairs_without_model_calls(tmp_path,monkeypatch):
    w,rows,before=fixture(tmp_path);assert len(before['clusters'])==9
    monkeypatch.setattr(storage,'openai_backend_from_env',lambda:(_ for _ in ()).throw(AssertionError('no VLM')))
    report=run(w,skip_library=True,mode='texture')
    assert report['glm_calls']==0 and report['clusters_after']==6
    after=[json.loads(l) for l in (w/'attributes.jsonl').read_text().splitlines()]
    for old,new in zip(rows,after):
        for key in ('instance_id','category_path','category_node_id','display_name_zh','object_name_hint','object_description','object_description_zh','raw_output'):
            assert old[key]==new[key]
        assert all(old['attributes'][k]==new['attributes'][k] for k in ('color','size','material','shape'))
        assert new['attribute_paths']['texture'][-1]['id'] in {n['id'] for n in ROOTS['texture']['children']}
    assert after[-1]['attributes']['texture']=='unknown'
    assert after[-1]['attribute_validation']['texture']['status']=='model_unknown'
    layout=json.loads((w/'dedup_tree_layout.json').read_text());assert layout['nodes']==before['nodes']
    groups={tuple(c['member_ids']) for c in layout['clusters']}
    assert ('1','2') in groups and ('3','4') in groups and ('6','7') in groups


def test_manual_texture_is_migrated_without_changing_other_manual_attributes(tmp_path):
    _,rows,_=fixture(tmp_path)
    old=deepcopy(rows[0]);override={'display_name_zh':'人工名称','attributes':{'texture':'wrinkled','color':'blue'},'attributes_zh':{'texture':'褶皱','color':'蓝色'}}
    updated,_=migrate_texture_row(old,ROOTS,override)
    assert old==rows[0]
    assert updated['attributes']['texture']=='undulating'
    assert override['attributes']=={'texture':'undulating','color':'blue'}
    assert override['display_name_zh']=='人工名称' and override['attributes_zh']['color']=='蓝色'
