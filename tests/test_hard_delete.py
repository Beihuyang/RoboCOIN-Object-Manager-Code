import json
from copy import deepcopy
from pathlib import Path
import pytest
from PIL import Image
import viewer
import stage4_dedup as stage
from stage4_dedup import items_fingerprint
from edit_transactions import read_json,read_record
from incremental_library import sync_tree


@pytest.fixture
def deletion_setup(tmp_path,monkeypatch):
    root=tmp_path;tracks=root/'objects/tracks';tracker=tracks/'scene/tracker_sam3';review=tracker.parent/'initial_sam3_sr_2k'
    review.mkdir(parents=True);tracker.mkdir()
    frame=tracker/'shared.jpg';Image.new('RGB',(24,24),'white').save(frame)
    rows=[]
    for number in (1,2):
        folder=tracker/f'object_{number:04d}';folder.mkdir()
        image=folder/'best_quality.jpg';Image.new('RGB',(12,12),'red').save(image)
        (folder/'mask.png').write_bytes(b'owned mask')
        rows.append({'instance_id':str(number),'tracker_backend':'sam3','session_key':'scene','object_id':number,
                     'annotation_complete':True,'track_manifest':str(tracker/'manifest.json'),
                     'best_quality_path':str(image),'canonical_source':str(image),'scene_frame_path':str(frame),
                     'attributes':{'category':'cup','color':'red','size':'small','material':'ceramic','shape':'container-like','texture':'smooth'}})
    manifest={'objects':[{'object_id':1},{'object_id':2}]}
    (tracker/'manifest.json').write_text(json.dumps(manifest));(review/'manifest.json').write_text(json.dumps(manifest))
    work=root/'objects/new_library_work';work.mkdir()
    attrs=work/'attributes.jsonl';attrs.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    overrides=work/'attribute_overrides.json';overrides.write_text('{}')
    layout={'nodes':[{'id':'manual.root','parent_id':None,'label_zh':'物体库'}],
            'clusters':[{'id':r['instance_id'],'node_id':'manual.root','member_ids':[r['instance_id']]} for r in rows],
            'trash_instance_ids':[],'source_fingerprint':items_fingerprint(rows)}
    tree=work/'dedup_tree_layout.json';tree.write_text(json.dumps(layout))
    library=root/'objects/new_library';registry=root/'objects/object_id_registry.json'
    monkeypatch.setattr(stage,'ATTR_CACHE',attrs);monkeypatch.setattr(stage,'OVERRIDES_PATH',overrides);monkeypatch.setattr(stage,'ID_REGISTRY_PATH',registry)
    monkeypatch.setattr(viewer,'ATTRIBUTE_OVERRIDES',overrides);monkeypatch.setattr(viewer,'DEDUP_TREE_PATH',tree)
    monkeypatch.setattr(viewer,'DEDUP_UNDO_DIR',work/'undo');monkeypatch.setattr(viewer,'TRACKS_DIR',tracks)
    monkeypatch.setattr(viewer,'LIBRARY_DIR',library)
    monkeypatch.setattr(viewer,'save_dedup_tree_layout',lambda value:viewer._write_json_atomic(tree,value))
    monkeypatch.setattr(viewer,'load_dedup_tree_layout',lambda:read_json(tree))
    monkeypatch.setattr(viewer,'_dedup_tree_payload',lambda value:value)
    monkeypatch.setattr(viewer,'_schedule_library_sync',lambda value:1)
    monkeypatch.setattr(viewer,'_assert_no_model_job',lambda:None)
    sync_tree(layout,stage.load_attributes(),library,registry)
    return root,tracker,review,attrs,tree,library,layout


def test_delete_is_real_shared_scene_preserved_and_undo_restores_all(deletion_setup):
    root,tracker,review,attrs,tree,library,layout=deletion_setup
    original_rows=read_json(attrs,'jsonl');index=read_json(library/'index.json')
    viewer.trash_dedup_tree_object(viewer.DedupTreeTrash(instance_id='1'))
    assert not (tracker/'object_0001').exists()
    assert (tracker/'object_0002').is_dir() and (tracker/'shared.jpg').is_file()
    assert [r['instance_id'] for r in read_json(attrs,'jsonl')]==['2']
    assert read_json(tree)['trash_instance_ids']==[]
    assert read_json(tracker/'manifest.json')['objects']==[{'object_id':2}]
    assert read_json(review/'manifest.json')['objects']==[{'object_id':2}]
    assert len(read_json(library/'index.json'))==1
    record=read_record(viewer._dedup_undo_snapshots()[-1]);assert record['version']==2 and 'layout' not in record
    viewer.undo_dedup_tree_edit(viewer.DedupTreeUndoRequest(compact=True))
    assert (tracker/'object_0001'/'mask.png').read_bytes()==b'owned mask'
    assert read_json(attrs,'jsonl')==original_rows and read_json(tree)==layout
    assert read_json(library/'index.json')==index


def test_delete_final_object_leaves_valid_empty_library(deletion_setup):
    root,tracker,review,attrs,tree,library,layout=deletion_setup
    viewer.trash_dedup_tree_object(viewer.DedupTreeTrash(instance_id='1'))
    viewer.trash_dedup_tree_object(viewer.DedupTreeTrash(instance_id='2'))
    assert viewer._dedup_tree_items()=={} and read_json(library/'index.json')=={}
    viewer.undo_dedup_tree_edit()
    assert set(viewer._dedup_tree_items())=={'2'}


def test_bulk_deletion_is_one_undo_step(deletion_setup):
    root,tracker,review,attrs,tree,library,layout=deletion_setup
    viewer.trash_many_dedup_tree_objects(viewer.DedupTreeTrashMany(instance_ids=['1','2']))
    assert len(viewer._dedup_undo_snapshots())==1 and read_json(library/'index.json')=={}
    assert not (tracker/'object_0001').exists() and not (tracker/'object_0002').exists()
    viewer.undo_dedup_tree_edit()
    assert read_json(tree)==layout and len(viewer._dedup_tree_items())==2


def test_deleted_asset_purged_only_after_it_falls_out_of_ten_steps(deletion_setup):
    root,tracker,review,attrs,tree,library,layout=deletion_setup
    viewer.trash_dedup_tree_object(viewer.DedupTreeTrash(instance_id='1'))
    record=read_record(viewer._dedup_undo_snapshots()[0]);stash=Path(record['transaction_dir'])
    for i in range(9):viewer.create_dedup_tree_cluster(viewer.DedupTreeCreateCluster(node_id='manual.root',name='簇'+str(i)))
    assert len(viewer._dedup_undo_snapshots())==10 and stash.exists()
    viewer.create_dedup_tree_cluster(viewer.DedupTreeCreateCluster(node_id='manual.root',name='第十一步'))
    assert len(viewer._dedup_undo_snapshots())==10 and not stash.exists()


def test_failed_physical_delete_rolls_back_records_and_library(deletion_setup,monkeypatch):
    from edit_transactions import FileTransaction
    root,tracker,review,attrs,tree,library,layout=deletion_setup
    rows=read_json(attrs,'jsonl');index=read_json(library/'index.json')
    remove=FileTransaction.remove
    def fail(self,path):
        if Path(path)==tracker/'object_0001':raise OSError('模拟删除失败')
        return remove(self,path)
    monkeypatch.setattr(FileTransaction,'remove',fail)
    with pytest.raises(OSError):viewer.trash_dedup_tree_object(viewer.DedupTreeTrash(instance_id='1'))
    assert read_json(attrs,'jsonl')==rows and read_json(tree)==layout and read_json(library/'index.json')==index
    assert (tracker/'object_0001'/'best_quality.jpg').exists() and not viewer._dedup_undo_snapshots()
