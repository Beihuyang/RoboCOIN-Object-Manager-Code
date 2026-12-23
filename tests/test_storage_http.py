"""Exercise real API/startup/worker behavior in a disposable mini project."""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request,urlopen
import pytest
from test_hard_delete import deletion_setup
from edit_transactions import FileTransaction,read_json,read_record


def test_real_api_recovers_interruption_saves_incrementally_and_undoes_hard_delete(tmp_path):
    source=Path(__file__).resolve().parents[1]
    monkey=pytest.MonkeyPatch()
    root,tracker,review,attrs,tree,library,layout=deletion_setup.__wrapped__(tmp_path,monkey)
    monkey.undo()
    from build_collector_package import CODE_FILES
    for rel in CODE_FILES:
        if (source/rel).is_file():shutil.copy2(source/rel,root/rel)
    shutil.copytree(source/'ontology',root/'ontology');shutil.copytree(source/'templates',root/'templates')
    tx=FileTransaction(tree.parent/'.edit_transactions')
    tx.write_json(tree,{**layout,'uncommitted':True}) # equivalent to a process dying before commit
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    base=f'http://127.0.0.1:{port}'
    def api(path,body=None):
        request=Request(base+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'})
        with urlopen(request,timeout=15) as response:return json.load(response)
    def settled():
        for _ in range(150):
            status=api('/api/dedup-tree/library-sync')
            if not status['pending']:
                assert not status['error'];return
            time.sleep(.05)
        raise AssertionError('background sync did not finish')
    log_path=root/'server.log'
    with log_path.open('wb') as log:
        process=subprocess.Popen([sys.executable,str(root/'viewer.py'),'--host','127.0.0.1','--port',str(port)],cwd=root,stdout=log,stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            if process.poll() is not None:raise AssertionError(log_path.read_text())
            try:api('/api/dedup-tree');break
            except Exception:time.sleep(.1)
        else:raise AssertionError(log_path.read_text())
        assert read_json(tree)==layout
        browser_path=Path('/home/hy/.cache/ms-playwright/chromium-1234/chrome-linux64/chrome')
        if browser_path.exists():
            from playwright.sync_api import sync_playwright
            with sync_playwright() as playwright:
                browser=playwright.chromium.launch(headless=True,executable_path=str(browser_path),args=['--no-sandbox'])
                page=browser.new_page();errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
                page.goto(base+'/dedup');page.wait_for_function('data?.object_count===2')
                page.evaluate("trashObject('1')")
                page.wait_for_function('!busy&&data.object_count===1')
                assert not (tracker/'object_0001').exists() and page.locator('#trashMembers .object').count()==0
                page.locator('#undoTreeButton').click()
                page.wait_for_function('!busy&&data.object_count===2')
                assert (tracker/'object_0001').exists() and not errors,errors
                browser.close()
            settled()
        before={str(p):p.stat().st_ino for p in library.rglob('*.jpg')}
        values={'color':'blue','size':'small','material':'ceramic','shape':'container-like','texture':'smooth'}
        result=api('/api/dedup-tree/clusters/1/attributes',{'name':'统一名称','attributes':values,'compact':True})
        assert result['tree_patch']['object_updates']['1']['attributes']['color']=='blue'
        settled()
        assert {str(p):p.stat().st_ino for p in library.rglob('*.jpg')}==before
        assert not (library.parent/'new_library_archive').exists()
        result=api('/api/dedup-tree/undo',{'compact':True});settled()
        assert result['tree_patch']['object_updates']['1']['attributes']['color']=='red'
        # A later attribute edit and its background publication must not invalidate
        # the deletion's undo through derived build timestamps or ID-index changes.
        api('/api/dedup-tree/trash-many',{'instance_ids':['1']});settled()
        api('/api/dedup-tree/clusters/2/attributes',{'attributes':values,'compact':True});settled()
        api('/api/dedup-tree/undo',{'compact':True});settled()
        api('/api/dedup-tree/undo',{'compact':True});settled()
        assert api('/api/dedup-tree')['object_count']==2 and (tracker/'object_0001').exists()
        api('/api/dedup-tree/trash-many',{'instance_ids':['1','2']});settled()
        assert api('/api/dedup-tree')['object_count']==0
        assert read_json(library/'index.json')=={} and not (tracker/'object_0001').exists()
        result=api('/api/dedup-tree/undo',{'compact':True});settled()
        assert result['tree']['object_count']==2 and (tracker/'object_0001').exists()
        assert read_json(tree)==layout
        for record in (tree.parent/'dedup_tree_undo').glob('*.gz'):
            assert read_record(record)['version']==2
        # Both singleton clusters have the same five attributes. A name-only
        # edit must retain their IDs through publication and a full page reload.
        index_before=read_json(library/'index.json')
        photos_before={str(p):p.stat().st_ino for p in library.rglob('*.jpg')}
        red_values={**values,'color':'red'}
        result=api('/api/dedup-tree/objects/1',{'name':'单个物体新名称','attributes':red_values,'compact':True})
        assert result['tree_patch']['clusters']==layout['clusters']
        settled()
        assert read_json(tree)['clusters']==layout['clusters']
        assert {c['id']:c['member_ids'] for c in api('/api/dedup-tree')['clusters']}=={c['id']:c['member_ids'] for c in layout['clusters']}
        index_after=read_json(library/'index.json')
        assert set(index_after)==set(index_before) and len(index_after)==2
        assert {str(p):p.stat().st_ino for p in library.rglob('*.jpg')}==photos_before
        api('/api/dedup-tree/undo',{'compact':True});settled()
        assert read_json(tree)==layout and read_json(library/'index.json')==index_before
        original = next(entry for entry in index_before.values() if entry['tree_cluster_id']=='1')
        assert original['path_id']=='root/0'
        category = api('/api/dedup-tree/nodes',{'name':'Cup','parent_id':'manual.root','compact':True})['node_id']
        api('/api/dedup-tree/clusters/1/move',{'node_id':category,'compact':True});settled()
        published = api('/api/new-library/export')[original['id']]
        assert published['path_id']=='root/cup/0' and published['path_aliases']==['root/0']
        assert published['instances']==original['instances']
        assert api('/api/dedup-tree/paths')['nodes'][category]=='root/cup'
        with urlopen(base+'/new-object/by-path?path_id=root%2F0',timeout=15) as response:
            assert response.url.endswith('/new-object/'+original['id'])
            assert 'root/cup/0' in response.read().decode()
        api('/api/dedup-tree/nodes/rename',{'name':'水杯','node_id':category,'compact':True})
        settled()
        assert api('/api/new-library/export')[original['id']]['path_id']=='root/cup/0'
        api('/api/dedup-tree/undo',{'compact':True});settled()
        api('/api/dedup-tree/undo',{'compact':True});settled()
        restored = api('/api/new-library/export')[original['id']]
        assert restored['path_id']=='root/0' and restored['path_aliases']==['root/cup/0']
        api('/api/dedup-tree/move',{'instance_id':'2','target_cluster_id':'1'});settled()
        merged = api('/api/new-library/export')[original['id']]
        assert {source['combined_id'] for source in merged['source_instances']} == {'root/0@1','root/0@2'}
        with urlopen(base+'/new-object/by-path?path_id=root%2Fcup%2F0%402',timeout=15) as response:
            assert response.url.endswith('/new-object/'+original['id']+'#instance-2')
            assert 'root/0@2' in response.read().decode()
        with pytest.raises(HTTPError) as missing:
            urlopen(base+'/new-object/by-path?path_id=root%2F0%40missing',timeout=15)
        assert missing.value.code == 404
        api('/api/dedup-tree/move',{'instance_id':'2','target_node_id':category});settled()
        export = api('/api/new-library/export')
        combined = {source['instance_id']:source['combined_id'] for entry in export.values() for source in entry['source_instances']}
        assert combined == {'1':'root/0@1','2':'root/cup/1@2'}
    finally:
        process.terminate()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.wait()
