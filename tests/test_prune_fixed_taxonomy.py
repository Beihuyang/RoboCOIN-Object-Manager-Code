import json
from copy import deepcopy

import pytest
import stage3_attribute as stage
import classify_fixed_tree as pipeline
import prune_fixed_taxonomy as pruning
import whole_tree_category_dedup as storage
from fixed_taxonomy import FixedTaxonomy
from stage4_dedup import items_fingerprint


def setup_data(tmp_path,monkeypatch):
    taxonomy_path=tmp_path/'fixed.json'
    entries=[('manual.root',None,'物体库'),('weapon','manual.root','武器'),('gun','weapon','枪械'),
             ('tobacco','manual.root','烟草制品'),('traffic','manual.root','交通工具'),('car','traffic','陆上载具'),
             ('container','manual.root','容器'),('cup','container','杯子'),
             ('empty','manual.root','空分支'),('empty_mid','empty','空中间节点'),('empty_leaf','empty_mid','空叶子'),
             ('occupied_parent','manual.root','已有物体的父节点'),('empty_child','occupied_parent','无物体的子节点')]
    nodes=[{'id':i,'parent_id':parent,'label':i,'label_zh':zh,'priority':k} for k,(i,parent,zh) in enumerate(entries)]
    taxonomy_path.write_text(json.dumps({'version':1,'root_id':'manual.root','nodes':nodes},ensure_ascii=False))
    monkeypatch.setattr(pipeline,'TAXONOMY_PATH',taxonomy_path)
    monkeypatch.setattr(stage,'_judgment_images',lambda r:[])
    tree=FixedTaxonomy(taxonomy_path)
    rows=[]
    for i,node in enumerate(['gun','tobacco','cup','occupied_parent']):
        rows.append({'instance_id':str(i),'annotation_complete':True,
                     'object_name_hint':'name'+str(i),'display_name_zh':'名称'+str(i),
                     'object_description':'kept description','object_description_zh':'保留描述',
                     'category_node_id':node,'category_path':tree.path_to(node),
                     'attributes':{'category':node,'color':'red','size':'small','material':'plastic','shape':'compact','texture':'smooth'}})
    path=tmp_path/'attributes.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    layout={'nodes':nodes,'clusters':[{'id':'c'+r['instance_id'],'node_id':r['category_node_id'],'member_ids':[r['instance_id']]} for r in rows],
            'source_fingerprint':items_fingerprint(rows),'trash_instance_ids':[]}
    (tmp_path/'dedup_tree_layout.json').write_text(json.dumps(layout))
    return path,taxonomy_path,deepcopy(rows)


class Backend:
    concurrency=2
    calls=0
    def generate_json(self,images,prompt,**kw):
        self.calls+=1
        tree=json.loads(prompt.split('完整树：',1)[1].split('\n',1)[0])
        assert not {'武器','枪械','烟草制品','交通工具','陆上载具'} & {n[2] for n in tree}
        return {'node_number':next(n[0] for n in tree if n[2]=='杯子')}, '{}'


def test_only_affected_instances_reclassified_and_empty_ancestors_pruned(tmp_path,monkeypatch):
    path,taxonomy_path,before=setup_data(tmp_path,monkeypatch);backend=Backend()
    report=pruning.run(path,backend,skip_library=True,taxonomy_path=taxonomy_path)
    after=[json.loads(l) for l in path.read_text().splitlines()]
    assert backend.calls==report['reclassified_objects']==2
    assert report['removed_branch_nodes']==5 and report['empty_nodes_removed']==4
    assert report['clusters']==2
    tree=FixedTaxonomy(taxonomy_path)
    assert set(tree.nodes)=={'manual.root','container','cup','occupied_parent'}
    assert [r['category_node_id'] for r in after]==['cup','cup','cup','occupied_parent']
    for a,b in zip(before,after):
        assert a['instance_id']==b['instance_id']
        assert all(a[k]==b[k] for k in ('object_name_hint','display_name_zh','object_description','object_description_zh'))
        assert all(a['attributes'][k]==b['attributes'][k] for k in ('color','size','material','shape','texture'))
    occupied= {r['category_node_id'] for r in after}
    assert all(tree.children(i) or i in occupied for i in tree.nodes if i!='manual.root')
    snapshot=next((tmp_path/'whole_tree_dedup_history').iterdir())
    manifest=json.loads((snapshot/'manifest.json').read_text())
    assert 'fixed_taxonomy' in manifest['before'] and 'fixed_taxonomy' in manifest['after']
    storage.undo(tmp_path)
    assert [json.loads(l) for l in path.read_text().splitlines()]==before
    assert len(FixedTaxonomy(taxonomy_path).nodes)==13


def test_failed_classification_changes_neither_taxonomy_nor_data(tmp_path,monkeypatch):
    path,taxonomy_path,_=setup_data(tmp_path,monkeypatch)
    originals={p:p.read_bytes() for p in (path,taxonomy_path,tmp_path/'dedup_tree_layout.json')}
    class Failing(Backend):
        def generate_json(self,*a,**kw):raise RuntimeError('request failed')
    with pytest.raises(RuntimeError,match='原树和数据均未修改'):
        pruning.run(path,Failing(),skip_library=True,taxonomy_path=taxonomy_path)
    assert all(p.read_bytes()==v for p,v in originals.items())


def test_save_error_restores_taxonomy_and_data_together(tmp_path,monkeypatch):
    path,taxonomy_path,_=setup_data(tmp_path,monkeypatch)
    originals={p:p.read_bytes() for p in (path,taxonomy_path,tmp_path/'dedup_tree_layout.json')}
    write=storage.write_json
    def fail_tree(p,data):
        if p==tmp_path/'dedup_tree_layout.json':raise OSError('test disk error')
        return write(p,data)
    monkeypatch.setattr(storage,'write_json',fail_tree)
    with pytest.raises(OSError,match='test disk error'):
        pruning.run(path,Backend(),skip_library=True,taxonomy_path=taxonomy_path)
    assert all(p.read_bytes()==v for p,v in originals.items())
