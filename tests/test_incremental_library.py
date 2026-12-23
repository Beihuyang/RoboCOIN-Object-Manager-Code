import json
from copy import deepcopy
from pathlib import Path
from PIL import Image
import pytest
import incremental_library
from edit_transactions import FileTransaction


def make_library(tmp_path):
    items=[]
    for i in ('a','b'):
        path=tmp_path/(i+'.jpg');Image.new('RGB',(16,16),'red' if i=='a' else 'blue').save(path)
        items.append({'instance_id':i,'tracker_backend':'sam3','session_key':'test','object_id':ord(i),
             'best_quality_path':str(path),'canonical_source':str(path),'display_name_zh':i,
             'attributes':{'category':'cup','color':'red','size':'small','material':'ceramic','shape':'container-like','texture':'smooth'}})
    layout={'nodes':[{'id':'root','label_zh':'物体库','parent_id':None}],
            'clusters':[{'id':i,'node_id':'root','member_ids':[i]} for i in ('a','b')]}
    lib=tmp_path/'objects/new_library';reg=tmp_path/'registry.json'
    return items,layout,lib,reg


def test_only_changed_object_metadata_written_images_and_other_object_untouched(tmp_path):
    items,layout,lib,reg=make_library(tmp_path)
    first=incremental_library.sync_tree(layout,items,lib,reg)
    images={str(p):p.stat().st_ino for p in lib.rglob('*.jpg')}
    other=next(v for v in first.values() if v['source_instances'][0]['instance_id']=='b')
    other_path=lib/other['id']/'metadata.json';other_stamp=other_path.stat().st_mtime_ns
    reg_bytes=reg.read_bytes()
    changed=deepcopy(items);changed[0]['attributes']['color']='blue';changed[0]['display_name_zh']='新名字'
    final=incremental_library.sync_tree(layout,changed,lib,reg)
    assert {str(p):p.stat().st_ino for p in lib.rglob('*.jpg')}==images
    assert other_path.stat().st_mtime_ns==other_stamp and reg.read_bytes()==reg_bytes
    assert not (lib.parent/'new_library_archive').exists()
    assert len(final)==2 # equal attributes are not an instruction to merge clusters


def test_failed_index_publication_rolls_back_metadata(tmp_path,monkeypatch):
    items,layout,lib,reg=make_library(tmp_path);incremental_library.sync_tree(layout,items,lib,reg)
    before={str(p):json.loads(p.read_text()) for p in lib.rglob('*.json')}
    write=FileTransaction.write_json
    def fail(self,path,value,*args,**kwargs):
        if Path(path)==lib/'index.json':raise OSError('test failure')
        return write(self,path,value,*args,**kwargs)
    monkeypatch.setattr(FileTransaction,'write_json',fail)
    items[0]['attributes']['color']='blue'
    with pytest.raises(OSError):incremental_library.sync_tree(layout,items,lib,reg)
    assert {str(p):json.loads(p.read_text()) for p in lib.rglob('*.json')}==before


def test_changed_source_updates_only_corresponding_picture(tmp_path):
    items,layout,lib,reg=make_library(tmp_path);first=incremental_library.sync_tree(layout,items,lib,reg)
    other=next(v for v in first.values() if v['source_instances'][0]['instance_id']=='b')
    image=lib/other['id']/'canonical.jpg';stamp=image.stat().st_mtime_ns
    Image.new('RGB',(16,16),'green').save(items[0]['best_quality_path'])
    incremental_library.sync_tree(layout,items,lib,reg)
    assert image.stat().st_mtime_ns==stamp


def test_deleted_cluster_path_is_not_reissued(tmp_path):
    items, layout, lib, reg = make_library(tmp_path)
    initial = incremental_library.sync_tree(layout, items, lib, reg)
    paths = {entry['tree_cluster_id']: entry['path_id'] for entry in initial.values()}
    assert paths == {'a': 'root/0', 'b': 'root/1'}
    layout['clusters'][0]['id'] = 'new-cluster'
    updated = incremental_library.sync_tree(layout, items, lib, reg)
    paths = {entry['tree_cluster_id']: entry['path_id'] for entry in updated.values()}
    assert paths == {'new-cluster': 'root/2', 'b': 'root/1'}


def test_english_node_code_upgrade_keeps_published_paths_as_aliases(tmp_path):
    from object_path_ids import FIXED_NODE_CODES, REGISTRY_NAME, assign_paths
    items, layout, lib, reg = make_library(tmp_path)
    for cluster, (node_id, name) in zip(layout['clusters'], FIXED_NODE_CODES.items()):
        layout['nodes'].append({'id': node_id, 'parent_id': 'root', 'label_zh': name})
        cluster['node_id'] = node_id
    legacy = {'root_id': 'root', 'node_codes': {'root': 'top'}}
    legacy['node_codes'].update({i: f'node-original-{code}' for i, code in FIXED_NODE_CODES.items()})
    previous = assign_paths(layout, {**legacy, 'node_codes': {k: v for k, v in legacy['node_codes'].items() if k not in FIXED_NODE_CODES}})
    assert {v['path_id'] for v in previous.values()} == {'root/phone/0', 'root/computer/0'}
    legacy['clusters'] = {
        c['id']: {f"root/{legacy['node_codes'][c['node_id']]}": 4} for c in layout['clusters']
    }
    legacy['next_number'] = {path: 7 for paths in legacy['clusters'].values() for path in paths}
    lib.parent.mkdir(parents=True)
    (lib.parent / REGISTRY_NAME).write_text(json.dumps(legacy))
    current = incremental_library.sync_tree(layout, items, lib, reg)
    assert {v['path_id']: v['path_aliases'] for v in current.values()} == {
        'root/phone/4': ['root/node-original-phone/4'],
        'root/computer/4': ['root/node-original-computer/4'],
    }
    assert incremental_library.sync_tree(layout, items, lib, reg) == current
