import json
from copy import deepcopy
from pathlib import Path

import pytest
from attribute_values import parse_attributes,resolve_attribute,saved_attribute_answer,assert_no_parse_errors
from recover_saved_attributes import recover_row,run
import whole_tree_category_dedup as storage
import dedup_tree
import stage3_attribute as stage
from fixed_taxonomy import FixedTaxonomy,CLASSIFICATION_VERSION


ROOTS=json.loads((Path(__file__).resolve().parents[1]/'ontology/attribute_taxonomies.json').read_text())['attributes']
SHORT={'color':'gray','size':'medium','material':'ceramic','shape':'container','texture':'smooth'}


@pytest.mark.parametrize('wrapper', ['ids','attributes','flat','paths'])
def test_short_values_and_full_ids_resolve_to_same_controlled_paths(wrapper):
    values=SHORT.copy()
    answer={'attribute_ids':values} if wrapper=='ids' else {'attributes':values} if wrapper=='attributes' else values if wrapper=='flat' else {'attribute_paths':{k:[k,v] for k,v in values.items()}}
    parsed=parse_attributes(answer,ROOTS)
    assert all(v['accepted_id']==k+'.'+values[k] and v['status']!='parse_error' for k,v in parsed.items())
    full=parse_attributes({'attribute_ids':{k:k+'.'+v for k,v in values.items()}},ROOTS)
    assert all(parsed[k]['path']==full[k]['path'] for k in ROOTS)


def test_alias_unknown_and_malformed_values_have_distinct_statuses():
    assert resolve_attribute(ROOTS['material'],'material.plastic')['accepted_id']=='material.polymer'
    assert resolve_attribute(ROOTS['color'],'灰色')['accepted_id']=='color.gray'
    assert resolve_attribute(ROOTS['color'],'unknown')['status']=='model_unknown'
    assert resolve_attribute(ROOTS['color'],'color.unknown')['status']=='model_unknown'
    assert resolve_attribute(ROOTS['color'],'无法判断')['status']=='model_unknown'
    for v in (None,[],False,'size.medium','grayish','color'):
        assert resolve_attribute(ROOTS['color'],v)['status']=='parse_error'
    root={'id':'test','children':[{'id':'test.unknown','label':'unknown'},{'id':'test.a','label':'same'},{'id':'test.b','label':'same'}]}
    assert resolve_attribute(root,'same')['status']=='parse_error'


def test_interpreter_never_marks_parse_errors_complete():
    tree=FixedTaxonomy();leaf=next(n for n in tree.all_nodes() if n['label_zh']=='碗')
    resolution=(tree.path_to(leaf['id']),[],1,None)
    attrs,meta=stage._interpret_all_attributes({'attribute_ids':SHORT},'{}',resolution)
    assert meta['annotation_complete'] and meta['attribute_parse_complete']
    assert attrs['shape']=='container-like'
    bad={**SHORT,'color':'not-in-options'}
    attrs,meta=stage._interpret_all_attributes({'attribute_ids':bad},'{}',resolution)
    assert meta['annotation_complete'] is False
    assert meta['attribute_validation']['color']['status']=='parse_error'
    assert meta['attributes_zh']['color']=='解析失败'
    _,unknown=stage._interpret_all_attributes({'attribute_ids':{k:'unknown' for k in ROOTS}},'{}',resolution)
    assert unknown['annotation_complete'] and not unknown['attribute_parse_errors']


def fixture(tmp_path):
    w=tmp_path/'work';w.mkdir()
    tree=FixedTaxonomy();leaf=next(n for n in tree.all_nodes() if n['label_zh']=='碗')
    rows=[]
    for i,color in enumerate(['gray','red']):
        values={**SHORT,'color':color}
        rows.append({'instance_id':str(i),'annotation_complete':True,'wordnet_selection_version':CLASSIFICATION_VERSION,
                     'category_path':tree.path_to(leaf['id']),'category_node_id':leaf['id'],'object_name_hint':'bowl',
                     'display_name_zh':'碗','object_description':'unchanged','object_description_zh':'原描述',
                     'attributes':{'category':leaf['label'],**{k:'unknown' for k in ROOTS}},
                     'attributes_zh':{k:'无法判断' for k in ROOTS},
                     'raw_output':json.dumps({'identity':'not the attribute reply','attributes':json.dumps({'attribute_ids':values})})})
    (w/'attributes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    old_layout=dedup_tree.generate_layout(rows)
    (w/'dedup_tree_layout.json').write_text(json.dumps(old_layout))
    return w,rows,old_layout


def test_saved_response_recovery_does_not_guess_or_overwrite_manual_values(tmp_path):
    w,rows,_=fixture(tmp_path)
    original=deepcopy(rows[0]);answer,source=saved_attribute_answer(original)
    assert answer['attribute_ids']==SHORT
    updated,changes=recover_row(original,ROOTS,{'attributes':{'color':'blue'}})
    assert original==rows[0] and len(changes)==4
    assert updated['attributes']['color']=='unknown'  # Raw human override remains separate.
    assert updated['attribute_validation']['color']['source']=='manual_override'
    bad=deepcopy(original);bad['raw_output']=json.dumps({'attribute_ids':{**SHORT,'color':'unlisted'}})
    updated,_=recover_row(bad,ROOTS)
    assert not updated['annotation_complete'] and updated['attributes_zh']['color']=='解析失败'
    with pytest.raises(ValueError):assert_no_parse_errors([updated])


def test_offline_recovery_splits_false_merges_without_any_model_call(tmp_path,monkeypatch):
    w,rows,old=fixture(tmp_path);assert len(old['clusters'])==1
    monkeypatch.setattr(storage,'openai_backend_from_env',lambda:(_ for _ in ()).throw(AssertionError('must not call GLM')))
    report=run(w,skip_library=True)
    assert report['glm_calls']==0 and report['restored_fields']==10
    assert report['before']['all_unknown_objects']==2 and report['after']['unknown_fields']==0
    new=json.loads((w/'dedup_tree_layout.json').read_text())
    assert len(new['clusters'])==2 and new['nodes']==old['nodes']
    restored=[json.loads(l) for l in (w/'attributes.jsonl').read_text().splitlines()]
    for a,b in zip(rows,restored):
        assert all(a.get(k)==b.get(k) for k in ('instance_id','category_path','category_node_id','display_name_zh','object_name_hint','object_description','object_description_zh','raw_output'))


def test_parse_errors_cannot_merge_as_model_unknown():
    items=[{'instance_id':str(i),'attributes':{k:'unknown' for k in ROOTS},'attribute_parse_complete':i>=2} for i in range(4)]
    groups=dedup_tree._cluster_node(items,{},0,0)
    assert sorted(groups)==[['0'],['1'],['2','3']]


def test_library_failure_rolls_back_attribute_recovery(tmp_path,monkeypatch):
    w,rows,layout=fixture(tmp_path);monkeypatch.setattr(storage,'WORK_DIR',w)
    library=tmp_path/'new_library';library.mkdir();(library/'sentinel').write_bytes(b'original library')
    registry=tmp_path/'object_id_registry.json';registry.write_bytes(b'original IDs')
    before=(w/'attributes.jsonl').read_bytes(),(w/'dedup_tree_layout.json').read_bytes()
    def fail(layout):
        (library/'sentinel').write_bytes(b'bad library');registry.write_bytes(b'bad IDs')
        raise RuntimeError('injected rebuild failure')
    monkeypatch.setattr(dedup_tree,'rebuild_library',fail)
    with pytest.raises(RuntimeError,match='injected'):run(w)
    assert before==((w/'attributes.jsonl').read_bytes(),(w/'dedup_tree_layout.json').read_bytes())
    assert (library/'sentinel').read_bytes()==b'original library' and registry.read_bytes()==b'original IDs'
