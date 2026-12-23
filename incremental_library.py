"""Publish only changed object records/assets into one current library."""
import json
from pathlib import Path
from edit_transactions import FileTransaction,read_json,recover
from object_path_ids import REGISTRY_NAME, assign_paths


def build(items,candidates,library_dir,registry_path,layout=None,progress_callback=None,transaction=None):
    import stage4_dedup as stage
    from project_paths import resolve_project_path
    library_dir=Path(library_dir);registry_path=Path(registry_path)
    journal_root=library_dir.parent/'.library_transactions'
    if transaction is None:recover(journal_root)
    by_id={i['instance_id']:i for i in items};union=stage.UnionFind(by_id)
    for pair in candidates:
        if pair['decision'] in ('merge','auto_merge'):union.union(pair['left_instance_id'],pair['right_instance_id'])
    groups={}
    for i in by_id:groups.setdefault(union.find(i),[]).append(by_id[i])
    registry=stage.load_id_registry(registry_path)
    old=read_json(library_dir/'index.json') or {}
    nodes={n['id']:n for n in (layout or {}).get('nodes',[])}
    clusters={frozenset(c['member_ids']):c for c in (layout or {}).get('clusters',[]) if c['member_ids']}
    previous_ids = {entry['tree_cluster_id']: uid for uid, entry in old.items() if entry.get('tree_cluster_id')}
    preferred_ids = {
        '|'.join(sorted(members)): previous_ids[cluster['id']]
        for members, cluster in clusters.items()
        if cluster['id'] in previous_ids
    }
    ids,new_registry=stage.assign_persistent_library_ids(list(groups.values()),registry,preferred_ids)
    path_registry_path = library_dir.parent / REGISTRY_NAME
    path_registry = read_json(path_registry_path) or {}
    paths = assign_paths(layout, path_registry) if layout is not None else {}
    def node_path(i):
        path=[];seen=set()
        while i in nodes and i not in seen:
            seen.add(i);n=nodes[i];path.append(n.get('display_label_zh') or n.get('label_zh') or n.get('label','待核对类别'));i=n.get('parent_id')
        return path[::-1]
    tx=transaction or FileTransaction(journal_root);library={}
    old_state=read_json(library_dir/'build_state.json') or {};image_sources={}
    try:
        for completed,group in enumerate(groups.values(),1):
            group.sort(key=lambda i:i['instance_id']);signature='|'.join(i['instance_id'] for i in group);uid=ids[signature]
            group_ids={i['instance_id'] for i in group}
            nominated={p.get('canonical_instance_id') for p in candidates if p['decision']=='merge' and p['left_instance_id'] in group_ids and p['right_instance_id'] in group_ids and p.get('canonical_instance_id') in group_ids}
            canonical=max([i for i in group if i['instance_id'] in nominated] or group,key=lambda i:(float(i.get('representative_quality_score',0)),i['instance_id']))
            directory=library_dir/uid
            if Path(uid).name!=uid or uid in ('.','..') or directory.is_symlink():raise ValueError('不安全的物体库ID')
            entry={'id':uid,'name':uid,'canonical_path':f'objects/new_library/{uid}/canonical.jpg','canonical_instance_id':canonical['instance_id'],
                   'canonical_selection':'manual' if nominated else 'highest_quality','attributes':stage.merge_attributes(group),
                   'display_name_zh':canonical.get('display_name_zh',''),'attributes_zh':canonical.get('attributes_zh',{}),
                   'instance_count':len(group),'instances':[f'objects/new_library/{uid}/instances/{i["instance_id"]}_best.jpg' for i in group],
                   'source_instances':[{k:i[k] for k in ('instance_id','tracker_backend','session_key','object_id')}|
                       {'representative_quality_score':float(i.get('representative_quality_score',0)),'best_quality_source':i['best_quality_path'],
                        'attributes':i['attributes'],'display_name_zh':i.get('display_name_zh',''),'attributes_zh':i.get('attributes_zh',{})} for i in group]}
            cluster=clusters.get(frozenset(group_ids))
            if cluster:
                name=cluster.get('display_name','').strip()
                entry.update(tree_cluster_id=cluster['id'],tree_cluster_name=name,tree_node_id=cluster['node_id'],tree_category_path_zh=node_path(cluster['node_id']))
                entry.update(paths.get(cluster['id'], {}))
                if name:entry['display_name_zh']=name
            # Inherited archives/tree metadata are retained for plain stage4 callers.
            elif layout is None:
                previous_entry = old.get(uid, {})
                entry.update({k:v for k,v in previous_entry.items() if k.startswith('tree_')})
                if group_ids == {i['instance_id'] for i in previous_entry.get('source_instances', [])}:
                    entry.update({k:previous_entry[k] for k in ('path_id','path_aliases') if k in previous_entry})
            library[uid]=entry
            sources={'canonical.jpg':resolve_project_path(canonical['canonical_source'])}
            sources.update({f'instances/{i["instance_id"]}_best.jpg':resolve_project_path(i['best_quality_path']) for i in group})
            for rel,source in sources.items():
                target=directory/rel
                # Source stat signatures detect retracking without hashing every unchanged image.
                st=source.stat();stamp=[str(source),st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_ino]
                image_sources[uid+'/'+rel]=stamp
                previous=old_state.get('image_sources',{}).get(uid+'/'+rel)
                if target.exists() and previous==stamp:continue
                if target.exists() and target.stat().st_size==st.st_size and stage.file_sha256(target)==stage.file_sha256(source):continue
                tx.install_file(source,target)
            # The internal state is separate, so public metadata/schema remain compatible.
            wanted={directory/rel for rel in sources}
            for image in directory.rglob('*.jpg') if directory.exists() else []:
                if image not in wanted:tx.remove(image)
            if old.get(uid)!=entry or not (directory/'metadata.json').exists():tx.write_json(directory/'metadata.json',entry,undoable=False)
            if progress_callback:progress_callback(completed,len(groups))
        for uid in old.keys()-library.keys():
            if Path(uid).name!=uid or uid in ('.','..') or (library_dir/uid).is_symlink():raise ValueError('不安全的旧物体库ID')
            tx.remove(library_dir/uid)
        # Do not update timestamps for unchanged ID records on every edit.
        for uid,record in list(new_registry['objects'].items()):
            previous=registry.get('objects',{}).get(uid)
            if previous and {k:v for k,v in record.items() if k!='updated_at'}=={k:v for k,v in previous.items() if k!='updated_at'}:
                new_registry['objects'][uid]=previous
        if new_registry['objects']==registry.get('objects') and new_registry['next_indices']==registry.get('next_indices'):
            new_registry=registry
        # These are derived projections. Recover them on a failed transaction,
        # but regenerate them from restored authoritative records during undo.
        tx.write_json(library_dir/'index.json',library,undoable=False)
        tx.write_json(registry_path,new_registry,undoable=False)
        if layout is not None:
            # Keep issued numbers reserved even when undo removes a cluster.
            tx.write_json(path_registry_path, path_registry, undoable=False)
        state=read_json(library_dir/'build_state.json') or {}
        fingerprint=stage.items_fingerprint(items)
        if state.get('source_fingerprint')!=fingerprint or state.get('image_sources')!=image_sources:
            from datetime import datetime,timezone
            tx.write_json(library_dir/'build_state.json',{'source_fingerprint':fingerprint,'instance_count':len(items),'built_at':datetime.now(timezone.utc).isoformat(),'image_sources':image_sources},undoable=False)
        if transaction is None:tx.commit()
        return library
    except BaseException:
        if transaction is None:tx.rollback()
        raise


def sync_tree(layout,items,library_dir,registry_path,progress_callback=None,transaction=None):
    import itertools
    trashed=set(layout.get('trash_instance_ids',[]));items=[i for i in items if i['instance_id'] not in trashed]
    known={i['instance_id'] for i in items};candidates=[]
    for c in layout['clusters']:
        for left,right in itertools.combinations([i for i in c['member_ids'] if i in known],2):
            candidates.append({'left_instance_id':left,'right_instance_id':right,'decision':'merge','canonical_instance_id':None})
    return build(items,candidates,library_dir,registry_path,layout,progress_callback,transaction)
