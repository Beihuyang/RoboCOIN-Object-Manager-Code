import json
from pathlib import Path
from edit_transactions import FileTransaction,read_record,read_json,difference,apply_difference,recover


def test_diff_is_small_and_reversible_for_large_row_list():
    old=[{'instance_id':str(i),'large':'unchanged'*40,'value':i} for i in range(2000)]
    new=[dict(v) for v in old];new[30]['value']='edited';new.pop(70)
    delta=difference(old,new)
    assert apply_difference(old,delta)==new and apply_difference(new,delta,True)==old
    assert len(json.dumps(delta))<len(json.dumps(old))/8


def test_recover_interrupted_multiple_files_and_deleted_asset(tmp_path):
    a=tmp_path/'a.json';b=tmp_path/'b.json';image=tmp_path/'object.jpg'
    a.write_text('{"a":1}');b.write_text('{"b":2}');image.write_bytes(b'original picture')
    tx=FileTransaction(tmp_path/'.edit_transactions',tmp_path/'undo')
    tx.write_json(a,{'a':3});tx.write_json(b,{'b':4});tx.remove(image)
    assert not image.exists()
    recover(tx.root)
    assert read_json(a)=={'a':1} and read_json(b)=={'b':2} and image.read_bytes()==b'original picture'


def test_differential_undo_and_ten_step_asset_expiry(tmp_path):
    root=tmp_path/'.edit_transactions';undo=tmp_path/'undo';data=tmp_path/'values.json';asset=tmp_path/'deleted.jpg'
    data.write_text('{"count":0}');asset.write_bytes(b'unique deletion recovery content')
    tx=FileTransaction(root,undo);tx.action='delete';tx.remove(asset);tx.write_json(data,{'count':1});tx.commit()
    first=sorted(undo.glob('*.gz'))[0];record=read_record(first)
    assert 'layout' not in record and record['changes'][0]['delta']
    stash=Path(record['moves'][0][1]);assert stash.exists() and not asset.exists()
    for i in range(2,11):
        t=FileTransaction(root,undo);t.action='edit';t.write_json(data,{'count':i});t.commit()
    assert len(list(undo.glob('*.gz')))==10 and stash.exists()
    t=FileTransaction(root,undo);t.action='edit';t.write_json(data,{'count':11});t.commit()
    assert len(list(undo.glob('*.gz')))==10 and not stash.exists()


def test_undo_restores_removed_source_and_replaced_image(tmp_path):
    root=tmp_path/'.edit_transactions';undo=tmp_path/'undo';image=tmp_path/'image.jpg';source=tmp_path/'new.jpg'
    image.write_bytes(b'old');source.write_bytes(b'new')
    tx=FileTransaction(root,undo);tx.action='replace';tx.install_file(source,image);tx.commit()
    record_path=next(undo.glob('*.gz'));record=read_record(record_path)
    assert image.read_bytes()==b'new'
    restore=FileTransaction(root,undo);restore.undo(record);restore.state['cleanup'].append(str(record_path));restore.commit()
    assert image.read_bytes()==b'old' and not list(undo.glob('*.gz'))


def test_sync_marker_recovered_on_crash_but_not_kept_in_undo(tmp_path):
    root=tmp_path/'.edit_transactions';undo=tmp_path/'undo';data=tmp_path/'data.json';marker=tmp_path/'pending'
    data.write_text('{"value":1}')
    tx=FileTransaction(root,undo);tx.action='edit';tx.write_json(data,{'value':2});tx.write_json(marker,5,undoable=False);tx.commit()
    record=read_record(next(undo.glob('*.gz')))
    assert len(record['changes'])==1 and marker.exists()
    marker.unlink()
    restore=FileTransaction(root);restore.undo(record);restore.commit()
    assert read_json(data)=={'value':1}


def test_committed_data_and_pending_sync_survive_callback_failure(tmp_path):
    data=tmp_path/'data.json';pending=tmp_path/'pending';root=tmp_path/'.edit_transactions'
    data.write_text('{"value":1}')
    tx=FileTransaction(root,tmp_path/'undo');tx.action='edit'
    tx.write_json(data,{'value':2});tx.write_json(pending,1,undoable=False)
    tx.callbacks.append(lambda:(_ for _ in ()).throw(OSError('background worker unavailable')))
    tx.commit()
    assert tx.callback_errors and read_json(data)=={'value':2} and pending.exists()
    recover(root)
    assert read_json(data)=={'value':2}


def test_startup_migrates_only_ten_legacy_undo_steps_without_changing_active_data(tmp_path,monkeypatch):
    import gzip
    import viewer
    tree=tmp_path/'tree.json';overrides=tmp_path/'overrides.json';undo=tmp_path/'undo';undo.mkdir()
    tree.write_text('{"value":12}');overrides.write_text('{"name":"12"}')
    for i in range(12):
        record={'version':1,'action':str(i),'layout':{'value':i},'attribute_overrides':{'name':str(i)}}
        (undo/f'{i:02}.json.gz').write_bytes(gzip.compress(json.dumps(record).encode()))
    before=(tree.read_bytes(),overrides.read_bytes())
    monkeypatch.setattr(viewer,'DEDUP_TREE_PATH',tree)
    monkeypatch.setattr(viewer,'ATTRIBUTE_OVERRIDES',overrides)
    monkeypatch.setattr(viewer,'DEDUP_UNDO_DIR',undo)
    viewer._migrate_differential_undo()
    assert (tree.read_bytes(),overrides.read_bytes())==before and len(list(undo.glob('*.gz')))==10
    for path in sorted(undo.glob('*.gz'),reverse=True):
        record=read_record(path);assert record['version']==2 and 'layout' not in record
        tx=FileTransaction(tmp_path/'.edit_transactions');tx.undo(record);tx.commit()
    assert read_json(tree)=={'value':2} and read_json(overrides)=={'name':'2'}
