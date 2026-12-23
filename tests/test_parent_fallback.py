from copy import deepcopy
import json
import stage3_attribute as stage
import whole_tree_category_dedup as review
from manual_taxonomy import ManualTaxonomy,ROOT_ID


def test_selected_candidate_is_verbatim_and_only_scene_candidates_affect_cache(tmp_path):
    assert stage._choose_object_name({'candidate_index':2,'object_name':'wrong'},['cup','Paper Board']) == ('Paper Board',2)
    p=tmp_path/'image';p.write_bytes(b'pixels')
    a={'best_quality_path':str(p),'review_source_prompts':['cup']}
    b={**a,'review_source_prompts':['bowl']}
    assert stage._fingerprint(a,'api') != stage._fingerprint(b,'api')


def test_uncertain_classification_stays_at_root_or_broad(tmp_path,monkeypatch):
    taxonomy=ManualTaxonomy(tmp_path/'dynamic.json')
    monkeypatch.setattr(stage,'_MANUAL_TAXONOMY',taxonomy)
    monkeypatch.setattr(stage,'_generate_json',lambda *a,**kw:({'node_number':0},'{}'))
    path,*_=stage._manual_taxonomy_choice([], 'unknown','unknown',None,None,'api','未知','未知')
    assert [n['id'] for n in path]==[ROOT_ID]
    answers=iter([({'node_number':1},'{}')])
    monkeypatch.setattr(stage,'_generate_json',lambda *a,**kw:next(answers))
    path,*_=stage._manual_taxonomy_choice([], 'unknown','unknown',None,None,'api','未知','未知')
    assert len(path)==2
    assert all(n.get('label_zh')!='待核对' for n in taxonomy.all_nodes())


def test_root_and_broad_objects_survive_dedup_rebuild_without_pending_nodes(tmp_path):
    taxonomy=ManualTaxonomy(tmp_path/'dynamic.json')
    broad=taxonomy.children(ROOT_ID)[0]
    rows=[{'instance_id':str(i),'annotation_complete':True,'category_path':taxonomy.path_to(node),
           'attributes':{'color':'red','size':'small','material':'plastic','shape':'compact','texture':'smooth'}}
          for i,node in enumerate([ROOT_ID,broad['id']])]
    path=tmp_path/'attributes.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    class Backend:
        def generate_json(self,*a,**kw):raise AssertionError('No concrete types to review')
    report=review.run(path,Backend(),skip_library=True)
    tree=json.loads((tmp_path/'dedup_tree_layout.json').read_text())
    assert report['objects']==2
    assert {c['node_id'] for c in tree['clusters']}=={ROOT_ID,broad['id']}
    assert not any(n.get('is_fallback') or n.get('label_zh')=='待核对' for n in tree['nodes'])


def test_current_data_transform_lifts_pending_and_reassigns_paper_and_knives():
    from update_current_taxonomy import transform
    from manual_taxonomy import _base_nodes
    nodes=_base_nodes()
    fixed={n['label_zh']:n for n in nodes}
    legacy={'id':'old.pending','parent_id':ROOT_ID,'label':'Unresolved','label_zh':'待核对'}
    medical={'id':'old.medical','parent_id':ROOT_ID,'label':'Medical','label_zh':'医护用品'}
    nodes.extend([legacy,medical])
    leaves=[
        {'id':'p','label':'paper','label_zh':'纸','parent_id':fixed['原材料']['id']},
        {'id':'k','label':'knife','label_zh':'刀','parent_id':fixed['武器']['id']},
        {'id':'b','label':'blade','label_zh':'刀刃','parent_id':fixed['武器']['id']},
        {'id':'u','label':'unknown','label_zh':'待核对','parent_id':fixed['工具']['id'],'is_fallback':True},
        {'id':'v','label':'unknown','label_zh':'待核对','parent_id':legacy['id'],'is_fallback':True},
        {'id':'m','label':'syringe','label_zh':'注射器','parent_id':medical['id']},
    ]
    for l in leaves:l.update(definition='type',definition_zh='类型')
    nodes.extend(leaves)
    rows=[{'instance_id':l['id'],'category_path':[fixed['固有物体'],next(n for n in nodes if n['id']==l['parent_id']),l],
           'attributes':{'color':'red'}} for l in leaves]
    old=deepcopy(rows)
    out,affected=transform(rows,{'nodes':nodes,'clusters':[]})
    assert rows==old
    assert affected==['m']
    by_id={r['instance_id']:r for r in out}
    assert by_id['p']['category_path'][1]['label_zh']=='纸巾与纸板'
    assert by_id['b']['category_path'][-1]['id']=='k'
    assert len(by_id['u']['category_path'])==2
    assert len(by_id['v']['category_path'])==len(by_id['m']['category_path'])==1
    assert all(r['attributes']['color']=='red' for r in out)
    review.tree_from_rows(out)
