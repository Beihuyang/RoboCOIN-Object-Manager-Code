import json
from copy import deepcopy
import pytest
import viewer
from dedup_tree import move_instance

REAL_PAYLOAD=viewer._dedup_tree_payload


@pytest.fixture
def cluster_setup(tmp_path,monkeypatch):
    overrides=tmp_path/'overrides.json';tree=tmp_path/'tree.json'
    initial={'a':{'display_name_zh':'人工名字','extra':'保留'},'other':{'display_name_zh':'无关'}}
    overrides.write_text(json.dumps(initial))
    options=viewer._review_attribute_options()
    attrs={k:v[1]['value'] for k,v in options.items()};attrs['color']='blue'
    layout={'nodes':[{'id':'cups','parent_id':None}],
            'clusters':[{'id':'target','node_id':'cups','member_ids':['a','b'],'display_name':'原簇名'},
                        {'id':'same','node_id':'cups','member_ids':['c']},
                        {'id':'other','node_id':'other-category','member_ids':['d']}],
            'trash_instance_ids':[]}
    tree.write_text(json.dumps(layout))
    base={i:{'instance_id':i,'display_name_zh':i,'attributes':dict(attrs)} for i in 'abcd'}
    for i in 'ab':base[i]['attributes']['color']='red'
    def items():
        result=deepcopy(base);data=json.loads(overrides.read_text())
        for i in result:
            result[i]['attributes'].update(data.get(i,{}).get('attributes',{}))
            if data.get(i,{}).get('display_name_zh'):result[i]['display_name_zh']=data[i]['display_name_zh']
        return result
    monkeypatch.setattr(viewer,'ATTRIBUTE_OVERRIDES',overrides)
    monkeypatch.setattr(viewer,'DEDUP_TREE_PATH',tree)
    monkeypatch.setattr(viewer,'DEDUP_UNDO_DIR',tmp_path/'undo')
    monkeypatch.setattr(viewer,'_assert_no_model_job',lambda:None)
    monkeypatch.setattr(viewer,'_ensure_dedup_tree_layout',lambda:json.loads(tree.read_text()))
    monkeypatch.setattr(viewer,'load_dedup_tree_layout',lambda:json.loads(tree.read_text()))
    monkeypatch.setattr(viewer,'save_dedup_tree_layout',lambda x:viewer._write_json_atomic(tree,x))
    monkeypatch.setattr(viewer,'_dedup_tree_items',items)
    monkeypatch.setattr(viewer,'_dedup_tree_payload',lambda x:x)
    monkeypatch.setattr(viewer,'_schedule_library_sync',lambda x:1)
    return overrides,tree,attrs,initial,layout


def test_all_members_updated_without_merging_other_clusters_and_undo_restores(cluster_setup):
    overrides,tree,attrs,initial,layout=cluster_setup
    result=viewer.update_dedup_tree_cluster_attributes('target',viewer.DedupTreeClusterAttributes(attributes=attrs))
    saved=json.loads(overrides.read_text())
    assert result['updated_count']==2 and result['merged_clusters']==0
    for i in 'ab':assert saved[i]['attributes']==attrs and saved[i]['attributes_zh']['color']=='蓝色'
    assert saved['a']['display_name_zh']=='人工名字' and saved['a']['extra']=='保留'
    assert saved['other']==initial['other'] and 'c' not in saved and 'd' not in saved
    clusters=result['tree']['clusters']
    assert next(c for c in clusters if c['id']=='target')['member_ids']==['a','b']
    assert next(c for c in clusters if c['id']=='other')['member_ids']==['d']
    viewer.undo_dedup_tree_edit()
    assert json.loads(overrides.read_text())==initial and json.loads(tree.read_text())==layout


def test_invalid_options_and_missing_cluster_do_not_write(cluster_setup):
    overrides,tree,attrs,_,_=cluster_setup
    before=(overrides.read_bytes(),tree.read_bytes())
    for cluster,values,code in [('target',{'color':'blue'},400),('target',{**attrs,'color':'invented'},400),('missing',attrs,404)]:
        with pytest.raises(viewer.HTTPException) as error:
            viewer.update_dedup_tree_cluster_attributes(cluster,viewer.DedupTreeClusterAttributes(attributes=values))
        assert error.value.status_code==code
        assert (overrides.read_bytes(),tree.read_bytes())==before


def test_failed_batch_restores_overrides_tree_and_undo_stack(cluster_setup,monkeypatch):
    overrides,tree,attrs,_,_=cluster_setup
    before=(overrides.read_bytes(),tree.read_bytes())
    monkeypatch.setattr(viewer,'save_dedup_tree_layout',lambda x:(_ for _ in ()).throw(OSError('test disk error')))
    with pytest.raises(OSError):viewer.update_dedup_tree_cluster_attributes('target',viewer.DedupTreeClusterAttributes(attributes=attrs))
    assert (overrides.read_bytes(),tree.read_bytes())==before
    assert not viewer._dedup_undo_snapshots()


def test_name_applies_to_all_final_members_and_undo_restores_names(cluster_setup):
    overrides,tree,attrs,initial,layout=cluster_setup
    result=viewer.update_dedup_tree_cluster_attributes('target',viewer.DedupTreeClusterAttributes(name='统一杯子',attributes=attrs))
    saved=json.loads(overrides.read_text())
    for i in 'ab':assert saved[i]['display_name_zh']=='统一杯子'
    assert 'c' not in saved
    assert saved['other']==initial['other'] and 'd' not in saved
    assert next(c for c in result['tree']['clusters'] if c['id']=='target')['display_name']=='统一杯子'
    undone=viewer.undo_dedup_tree_edit(viewer.DedupTreeUndoRequest(compact=True))
    assert 'tree_patch' in undone
    assert undone['tree_patch']['object_updates']['a']['display_name_zh']=='人工名字'
    assert json.loads(overrides.read_text())==initial and json.loads(tree.read_text())==layout


@pytest.mark.parametrize('singleton',[False,True])
@pytest.mark.parametrize('name_only',[False,True])
def test_single_mask_edit_preserves_manual_clusters_even_when_attributes_match(cluster_setup,singleton,name_only):
    overrides,tree,attrs,initial,layout=cluster_setup
    if singleton:
        layout['clusters'][0]['member_ids']=['a']
        layout['clusters'][2]['member_ids'].append('b')
        tree.write_text(json.dumps(layout))
    before=json.loads(overrides.read_text())
    if name_only:
        before['a']['attributes']=dict(attrs)
        overrides.write_text(json.dumps(before))
    result=viewer.update_dedup_tree_object('a',viewer.DedupTreeObjectUpdate(name='只改这个物体',attributes=attrs,compact=True))
    assert result['tree_patch']['clusters']==layout['clusters']
    assert json.loads(tree.read_text())['clusters']==layout['clusters']
    assert set(result['tree_patch']['object_updates'])=={'a'}
    saved=json.loads(overrides.read_text())
    assert saved['a']['display_name_zh']=='只改这个物体' and saved['a']['attributes']==attrs
    assert saved['a']['extra']=='保留'
    assert {i:v for i,v in saved.items() if i!='a'}=={i:v for i,v in before.items() if i!='a'}
    viewer.undo_dedup_tree_edit(viewer.DedupTreeUndoRequest(compact=True))
    assert json.loads(tree.read_text())==layout and json.loads(overrides.read_text())==before


def test_create_empty_cluster_persists_and_accepts_dragged_members(cluster_setup,monkeypatch):
    overrides,tree,attrs,initial,layout=cluster_setup
    before=overrides.read_bytes()
    result=viewer.create_dedup_tree_cluster(viewer.DedupTreeCreateCluster(node_id='cups',name='新杯子簇'))
    created=next(c for c in result['tree']['clusters'] if c['id']==result['cluster_id'])
    assert created['member_ids']==[] and created['keep_empty'] and created['display_name']=='新杯子簇'
    assert overrides.read_bytes()==before
    # The response builder must expose empty clusters instead of silently dropping them.
    import stage3_attribute
    monkeypatch.setattr(stage3_attribute,'find_instances',lambda *a:[])
    monkeypatch.setattr(viewer,'load_library',lambda:{})
    monkeypatch.setattr(viewer,'_dedup_tree_object',lambda item,*args:item)
    shown=REAL_PAYLOAD(result['tree'])
    assert any(c['id']==created['id'] and c['members']==[] for c in shown['clusters'])
    viewer.undo_dedup_tree_edit()
    assert json.loads(tree.read_text())==layout
    result=viewer.create_dedup_tree_cluster(viewer.DedupTreeCreateCluster(node_id='cups',name='新杯子簇'))
    current=result['tree'];other={'id':'other-empty','node_id':'cups','member_ids':[],'keep_empty':True}
    current['clusters'].append(other)
    move_instance(current,'a',result['cluster_id'])
    assert next(c for c in current['clusters'] if c['id']==result['cluster_id'])['member_ids']==['a']
    assert other in current['clusters']


def test_cluster_creation_rejects_unknown_node_and_whitespace_name(cluster_setup):
    overrides,tree,attrs,initial,layout=cluster_setup
    before=tree.read_bytes()
    for node,name in [('missing','簇名'),('cups','   ')]:
        with pytest.raises(viewer.HTTPException):
            viewer.create_dedup_tree_cluster(viewer.DedupTreeCreateCluster(node_id=node,name=name))
        assert tree.read_bytes()==before


def test_entire_cluster_moves_to_root_without_full_object_payload_and_undo(cluster_setup,monkeypatch):
    overrides,tree,attrs,initial,layout=cluster_setup
    layout['nodes']=[{'id':'root','parent_id':None},{'id':'cups','parent_id':'root'}]
    tree.write_text(json.dumps(layout))
    before=overrides.read_bytes()
    monkeypatch.setattr(viewer,'_dedup_tree_payload',lambda x:(_ for _ in ()).throw(AssertionError('compact edits must not rebuild all objects')))
    response=viewer.move_dedup_tree_cluster_to_root('target',viewer.DedupTreeClusterAction(compact=True))
    patch=response['tree_patch'];cluster=next(c for c in patch['clusters'] if c['id']=='target')
    assert cluster['node_id']=='root' and cluster['member_ids']==['a','b']
    assert next(c for c in patch['clusters'] if c['id']=='same')['node_id']=='cups'
    assert overrides.read_bytes()==before
    undone=viewer.undo_dedup_tree_edit(viewer.DedupTreeUndoRequest(compact=True))
    assert undone['tree_patch']['clusters']==layout['clusters']


def test_delete_empty_and_nonempty_cluster_preserves_all_objects_and_undo(cluster_setup):
    overrides,tree,attrs,initial,layout=cluster_setup
    original_members=sorted(i for c in layout['clusters'] for i in c['member_ids'])
    response=viewer.delete_dedup_tree_cluster('target',viewer.DedupTreeClusterAction())
    clusters=response['tree']['clusters']
    assert not any(c['id']=='target' for c in clusters)
    assert sorted(i for c in clusters for i in c['member_ids'])==original_members
    assert all(c['node_id']=='cups' and len(c['member_ids'])==1 for c in clusters if any(i in 'ab' for i in c['member_ids']))
    viewer.undo_dedup_tree_edit()
    assert json.loads(tree.read_text())==layout
    created=viewer.create_dedup_tree_cluster(viewer.DedupTreeCreateCluster(node_id='cups',name='空簇'))
    viewer.delete_dedup_tree_cluster(created['cluster_id'],viewer.DedupTreeClusterAction())
    assert json.loads(tree.read_text())==layout
    viewer.undo_dedup_tree_edit()
    assert any(c['id']==created['cluster_id'] and not c['member_ids'] for c in json.loads(tree.read_text())['clusters'])


def test_root_noop_and_missing_cluster_do_not_create_undo(cluster_setup):
    overrides,tree,attrs,initial,layout=cluster_setup
    response=viewer.move_dedup_tree_cluster_to_root('target',viewer.DedupTreeClusterAction())
    assert response['unchanged'] and not viewer._dedup_undo_snapshots()
    with pytest.raises(viewer.HTTPException):viewer.delete_dedup_tree_cluster('missing',viewer.DedupTreeClusterAction())
    assert json.loads(tree.read_text())==layout


def test_compact_attribute_save_returns_changed_objects_with_one_override_write(cluster_setup,monkeypatch):
    overrides,tree,attrs,initial,layout=cluster_setup
    write=viewer._write_json_atomic;writes=[]
    def counted_write(path,value):
        if path==overrides:writes.append(1)
        return write(path,value)
    monkeypatch.setattr(viewer,'_write_json_atomic',counted_write)
    monkeypatch.setattr(viewer,'_dedup_tree_payload',lambda x:(_ for _ in ()).throw(AssertionError('must not rebuild full object payload')))
    result=viewer.update_dedup_tree_cluster_attributes('target',viewer.DedupTreeClusterAttributes(name='统一名称',attributes=attrs,compact=True))
    assert 'tree' not in result and len(writes)==1
    updates=result['tree_patch']['object_updates']
    assert set(updates)=={'a','b'}
    assert all(v['display_name_zh']=='统一名称' and v['attributes']['color']=='blue' for v in updates.values())
    undone=viewer.undo_dedup_tree_edit(viewer.DedupTreeUndoRequest(compact=True))
    assert undone['tree_patch']['object_updates']['a']['attributes']['color']=='red'
    assert undone['tree_patch']['object_updates']['a']['display_name_zh']=='人工名字'
    assert json.loads(overrides.read_text())==initial


def test_disk_full_snapshot_failure_returns_507_without_changing_annotations(cluster_setup,monkeypatch):
    import errno
    import asyncio
    overrides,tree,attrs,initial,layout=cluster_setup
    before=(overrides.read_bytes(),tree.read_bytes())
    import edit_transactions
    original_write=edit_transactions.atomic_bytes
    def full(path,content):
        if str(path).endswith('.json.gz'):raise OSError(errno.ENOSPC,'disk full')
        return original_write(path,content)
    from pathlib import Path
    monkeypatch.setattr(edit_transactions,'atomic_bytes',full)
    with pytest.raises(OSError) as error:
        viewer.update_dedup_tree_cluster_attributes('target',viewer.DedupTreeClusterAttributes(attributes=attrs,compact=True))
    response=asyncio.run(viewer.storage_error_response(None,error.value))
    assert response.status_code==507 and '磁盘空间不足' in json.loads(response.body)['detail']
    assert json.loads(overrides.read_text())==json.loads(before[0]) and json.loads(tree.read_text())==json.loads(before[1])
    assert not list(viewer.DEDUP_UNDO_DIR.glob('*.tmp'))
