import json
from copy import deepcopy
from pathlib import Path

import pytest
import stage3_attribute as stage
import whole_tree_category_dedup as storage
from fixed_taxonomy import FixedTaxonomy,classify_path,CLASSIFICATION_VERSION
import classify_fixed_tree as pipeline
from fixed_taxonomy import MASK_TARGET_INSTRUCTION


class Backend:
    concurrency=2
    def generate_json(self,images,prompt,**kw):
        assert MASK_TARGET_INSTRUCTION in prompt
        tree=json.loads(prompt.split('完整树：',1)[1].split('\n',1)[0])
        assert len(tree)==len(FixedTaxonomy().nodes)
        if '"名称": "未知"' in prompt:return {'node_number':0}, '{}'
        return {'node_number':next(n[0] for n in tree if n[2]=='杯子')}, '{}'


def test_entire_fixed_tree_is_sent_once_and_deep_path_is_reconstructed_locally():
    tree=FixedTaxonomy();before=tree.all_nodes()
    assert len(before)>1
    assert any(n['label_zh']=='垃圾' and n['parent_id']=='manual.root' for n in before)
    with pytest.raises(ValueError):tree.add_dynamic('anything','new')
    path,steps,calls,_=classify_path([], '烧杯','杯子',Backend().generate_json,tree)
    assert [n['label_zh'] for n in path]==['物体库','容器','杯子'] and calls==1
    sensor=next(n for n in tree.all_nodes() if n['label_zh']=='传感器')
    expected=tree.path_to(sensor['id'])
    def generate(images,prompt):
        rows=json.loads(prompt.split('完整树：',1)[1].split('\n',1)[0])
        assert len(rows)==len(before)
        assert all(rows[i][1]==(None if n['parent_id'] is None else next(j for j,p in enumerate(before) if p['id']==n['parent_id'])) for i,n in enumerate(before))
        return {'node_number':next(i for i,n in enumerate(before) if n['id']==sensor['id'])}, '{}'
    result,*_=classify_path([], '传感器','器件',generate,tree)
    assert result==expected and len(result)>3
    assert tree.all_nodes()==before


def test_parent_stop_and_invalid_new_never_create_nodes():
    tree=FixedTaxonomy();before=tree.all_nodes()
    path,*_=classify_path([], '未知','未知',lambda *a:({'node_number':0},'{}'),tree)
    assert len(path)==1
    with pytest.raises(ValueError,match='非法'):
        classify_path([], '新物体','描述',lambda *a:({'node_number':'NEW','new_type':{'name_zh':'新增'}},'{}'),tree)
    assert tree.all_nodes()==before


def test_invalid_json_is_retried_without_guessing_a_node():
    tree=FixedTaxonomy();attempts=[]
    def generate(images,prompt):
        attempts.append(prompt)
        if len(attempts)==1:raise json.JSONDecodeError('not an object','17',0)
        return {'node_number':0}, '{}'
    path,steps,calls,_=classify_path([], '未知','描述',generate,tree)
    assert calls==2 and len(path)==1 and len(steps)==1


def test_reclassification_preserves_identity_attributes_and_clusters_only_inside_fixed_nodes(tmp_path,monkeypatch):
    monkeypatch.setattr(stage,'_judgment_images',lambda row:[])
    names=['烧杯','保温杯','未知']
    rows=[{'instance_id':str(i),'annotation_complete':True,'display_name_zh':name,'object_name_hint':'old',
           'object_description':'kept description','object_description_zh':'原描述',
           'category_path':[{'id':'manual.root'}],
           'attributes':{'category':'old','color':'red','size':'small','material':'plastic','shape':'compact','texture':'smooth'}} for i,name in enumerate(names)]
    old=deepcopy(rows);path=tmp_path/'attributes.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    report=pipeline.run(path,Backend(),skip_library=True)
    after=[json.loads(l) for l in path.read_text().splitlines()]
    assert report['objects']==3 and report['clusters']==2
    assert report['leaf_objects']==2 and report['stopped_at_parent']==1
    for a,b in zip(old,after):
        assert a['instance_id']==b['instance_id']
        assert all(a[k]==b[k] for k in ('display_name_zh','object_name_hint','object_description','object_description_zh'))
        assert all(a['attributes'][k]==b['attributes'][k] for k in ('color','size','material','shape','texture'))
        assert b['wordnet_selection_version']==CLASSIFICATION_VERSION
    layout=json.loads((tmp_path/'dedup_tree_layout.json').read_text())
    assert layout['nodes']==FixedTaxonomy().all_nodes()
    monkeypatch.setattr(storage,'openai_backend_from_env',lambda:(_ for _ in ()).throw(AssertionError('must not semantically deduplicate fixed nodes')))
    storage.run(path,skip_library=True)
    assert json.loads((tmp_path/'dedup_tree_layout.json').read_text())['nodes']==layout['nodes']


def test_approved_branches_and_boundaries():
    taxonomy=FixedTaxonomy();nodes=taxonomy.all_nodes()
    by={n['label_zh']:n for n in nodes}
    assert {n['label_zh'] for n in taxonomy.children(by['几何玩具']['id'])}<={'方块','圆柱体','锥体','三角块','拱形块','球体'}
    assert not taxonomy.children(by['柑橘']['id'])
    assert not {'华夫饼','杏','圆锥体','棱锥体','纸材料','清洁剂','洗护制品'} & by.keys()
    assert by['书写纸']['parent_id']==by['图文用品']['id']
    assert by['纸板材料']['parent_id']==by['原材料']['id']
    assert MASK_TARGET_INSTRUCTION in stage._object_name_prompt(['cup'])
    assert MASK_TARGET_INSTRUCTION in stage._all_attributes_prompt()


def test_identity_and_classification_preserve_attributes_and_resume_failures(tmp_path,monkeypatch):
    monkeypatch.setattr(stage,'_judgment_images',lambda row:['mask','context'])
    class NamingBackend(Backend):
        failed=True
        names=0
        categories=0
        def generate_json(self,images,prompt,**kw):
            assert images==['mask','context']
            assert MASK_TARGET_INSTRUCTION in prompt
            if '完整树：' not in prompt:
                self.names+=1
                return {'candidate_index':1,'object_name':'invented','object_name_zh':'杯子',
                        'object_description':'a cup','object_description_zh':'目标是杯子'}, '{}'
            self.categories+=1
            if self.failed:raise RuntimeError('test request failed')
            return super().generate_json(images,prompt,**kw)
    backend=NamingBackend()
    attrs={'category':'old','color':'red','size':'small','material':'plastic','shape':'compact','texture':'smooth'}
    row={'instance_id':'abc','annotation_complete':True,'object_name_hint':'old','display_name_zh':'旧名',
         'object_description':'old','object_description_zh':'旧描述','review_source_prompts':['cup'],
         'category_path':[{'id':'manual.root'}],'attributes':attrs}
    path=tmp_path/'attributes.jsonl';original=json.dumps(row)+'\n';path.write_text(original)
    overrides=tmp_path/'attribute_overrides.json'
    overrides.write_text(json.dumps({'abc':{'display_name_zh':'人工旧名','attributes':{'color':'blue'}}}))
    with pytest.raises(RuntimeError,match='部分分类请求失败'):
        pipeline.run(path,backend,skip_library=True,rename=True)
    assert path.read_text()==original and backend.names==1
    backend.failed=False
    report=pipeline.run(path,backend,skip_library=True,rename=True)
    assert backend.names==1 # classification failure reuses the completed new naming call
    assert report['identity_updated']==1 and report['selected_candidates']==1
    result=json.loads(path.read_text())
    assert result['object_name_hint']=='cup' and result['display_name_zh']=='杯子'
    assert result['object_description_zh']=='目标是杯子'
    assert result['attributes']=={**attrs,'color':'blue','category':'cup'}
    assert json.loads(overrides.read_text())['abc']['display_name_zh']=='杯子'
